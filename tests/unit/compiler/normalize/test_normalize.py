"""Normalization: each rewrite on a small program, and bit-exactness on the frontend fixtures."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from merlin.compiler.frontend import ir, open_bundle, prepare
from merlin.compiler.normalize import normalize
from merlin.compiler.normalize.check import check
from merlin.verification import reference

FIXTURES = Path(__file__).resolve().parents[3] / "fixtures" / "frontend"
ID = "affine_map<(d0, d1) -> (d0, d1)>"
T = "affine_map<(d0, d1) -> (d1, d0)>"


def _pointwise(result, source, op, prov, *, out="%e", in_map=ID, attrs=""):
    extra = f', "prov.int8_conversion" = {attrs}' if attrs else ""
    return f"""
  {result} = linalg.generic {{indexing_maps = [{in_map}, {ID}], iterator_types = ["parallel", "parallel"]}}
      ins({source} : tensor<4x4xf32>) outs({out} : tensor<4x4xf32>)
      attrs = {{"prov.op" = "{prov}", "prov.original_sites" = ["{prov}"]{extra}}} {{
  ^bb0(%i: f32, %o: f32):
    %n = {op} %i : f32
    linalg.yield %n : f32
  }} -> tensor<4x4xf32>"""


def _program(body: str, args: str, results: str, kinds: list[str]):
    text = f"func.func @main({args}) -> ({results}) {{{body}\n}}\n"
    module = ir.parse(text)
    prepared_text = ir.print_generic(module)
    arguments = [SimpleNamespace(index=i, name=f"a{i}", kind=k) for i, k in enumerate(kinds)]
    return SimpleNamespace(name="main", prepared_text=prepared_text, prepared_sha256="",
                           program=SimpleNamespace(arguments=arguments))


def _same_values(prepared, normalized, arguments):
    before = reference.evaluate(reference.parse(prepared.prepared_text), arguments)
    after = reference.evaluate(reference.parse(normalized.text), normalized.bind(arguments))
    return all(np.array_equal(a, b) for a, b in zip(before, after, strict=True))


def _ops(normalized, name):
    return [op for op in ir.entry_function(normalized.module).body.block.ops if op.name == name]


def test_identity_reshapes_and_whole_slices_fold():
    body = """
  %a = tensor.expand_shape %x [[0, 1], [2]] output_shape [2, 2, 4] : tensor<4x4xf32> into tensor<2x2x4xf32>
  %b = tensor.collapse_shape %a [[0, 1], [2]] : tensor<2x2x4xf32> into tensor<4x4xf32>
  %c = tensor.extract_slice %b[0, 0] [4, 4] [1, 1] : tensor<4x4xf32> to tensor<4x4xf32>"""
    prepared = _program(body + "\n  return %c : tensor<4x4xf32>", "%x: tensor<4x4xf32>", "tensor<4x4xf32>", ["input"])
    normalized = normalize(prepared)
    assert normalized.rewrites["canonicalize"] == 5  # two folds and three unread reshapes/slices
    assert not list(ir.entry_function(normalized.module).body.block.ops)[:-1]


def test_duplicates_merge_across_provenance_but_anchors_stay():
    body = (
        "\n  %e = tensor.empty() : tensor<4x4xf32>"
        + _pointwise("%a", "%x", "math.exp", "first")
        + _pointwise("%b", "%x", "math.exp", "second")
        + _pointwise("%q0", "%x", "math.floor", "quantize", attrs="0")
        + _pointwise("%q1", "%x", "math.floor", "quantize", attrs="1")
        + "\n  return %a, %b, %q0, %q1 : tensor<4x4xf32>, tensor<4x4xf32>, tensor<4x4xf32>, tensor<4x4xf32>"
    )
    prepared = _program(body, "%x: tensor<4x4xf32>", ", ".join(["tensor<4x4xf32>"] * 4), ["input"])
    normalized = normalize(prepared)
    generics = _ops(normalized, "linalg.generic")
    assert len(generics) == 3
    assert sorted(op.attributes["prov.op"].data for op in generics) == ["first", "quantize", "quantize"]
    traced = _ops(normalize(prepared, trace_origins=True), "linalg.generic")
    assert [a.data for a in traced[0].attributes["prov.original_sites"]] == ["first", "second"]
    x = np.random.default_rng(0).standard_normal((4, 4)).astype(np.float32)
    assert _same_values(prepared, normalized, [x])


def test_stored_weight_transposes_move_to_the_binding():
    body = """
  %e = tensor.empty() : tensor<4x4xf32>
  %wt = linalg.transpose ins(%w : tensor<4x4xf32>) outs(%e : tensor<4x4xf32>) permutation = [1, 0]
  %xt = linalg.transpose ins(%x : tensor<4x4xf32>) outs(%e : tensor<4x4xf32>) permutation = [1, 0]
  %z = arith.constant 0.0 : f32
  %acc = tensor.splat %z : tensor<4x4xf32>
  %m = linalg.matmul ins(%xt, %wt : tensor<4x4xf32>, tensor<4x4xf32>) outs(%acc : tensor<4x4xf32>) -> tensor<4x4xf32>
  return %m : tensor<4x4xf32>"""
    prepared = _program(body, "%x: tensor<4x4xf32>, %w: tensor<4x4xf32>", "tensor<4x4xf32>", ["input", "parameter"])
    normalized = normalize(prepared)
    assert [layout.record() for layout in normalized.layouts] == [
        {"argument": 1, "name": "a1", "permutation": [1, 0], "stored_shape": [4, 4], "bound_shape": [4, 4]}]
    assert len(_ops(normalized, "linalg.transpose")) == 1  # the input's transpose stays
    rng = np.random.default_rng(1)
    x, w = (rng.standard_normal((4, 4)).astype(np.float32) for _ in range(2))
    assert np.array_equal(normalized.bind([x, w])[1], w.T)
    assert _same_values(prepared, normalized, [x, w])


def test_pointwise_chains_fuse_except_a_contraction_exit():
    body = (
        "\n  %e = tensor.empty() : tensor<4x4xf32>"
        + _pointwise("%a", "%x", "arith.negf", "neg", in_map=T)
        + _pointwise("%b", "%a", "math.exp", "exp")
        + """
  %z = arith.constant 0.0 : f32
  %acc = tensor.splat %z : tensor<4x4xf32>
  %m = linalg.matmul ins(%b, %x : tensor<4x4xf32>, tensor<4x4xf32>) outs(%acc : tensor<4x4xf32>) -> tensor<4x4xf32>"""
        + _pointwise("%c", "%m", "math.tanh", "exit")
        + _pointwise("%d", "%c", "math.absf", "exit2")
        + "\n  return %d : tensor<4x4xf32>"
    )
    prepared = _program(body, "%x: tensor<4x4xf32>", "tensor<4x4xf32>", ["input"])
    normalized = normalize(prepared)
    assert normalized.rewrites["fuse-pointwise"] == 1
    generics = _ops(normalized, "linalg.generic")
    assert [op.attributes["prov.op"].data for op in generics] == ["exp", "exit", "exit2"]
    assert [a.data for a in generics[0].attributes["prov.fused"].data] == ["neg"]
    traced = _ops(normalize(prepared, trace_origins=True), "linalg.generic")
    assert [a.data for a in traced[0].attributes["prov.original_sites"]] == ["neg", "exp"]
    x = np.random.default_rng(2).standard_normal((4, 4)).astype(np.float32)
    assert _same_values(prepared, normalized, [x])


def test_outlined_pipeline_keeps_fused_and_duplicate_host_sites():
    from merlin.compiler.frontend.prepare import FrontendProgram
    from merlin.compiler.pipeline import lower_prepared

    body = (
        "\n  %e = tensor.empty() : tensor<4x4xf32>"
        + _pointwise("%a", "%x", "arith.negf", "neg")
        + _pointwise("%b", "%a", "math.exp", "first")
        + _pointwise("%c", "%a", "math.exp", "second")
        + "\n  return %b, %c : tensor<4x4xf32>, tensor<4x4xf32>"
    )
    source = _program(body, "%x: tensor<4x4xf32>", "tensor<4x4xf32>, tensor<4x4xf32>", ["input"])
    lowered = lower_prepared(FrontendProgram.from_prepared_ir("main", source.prepared_text), [], outlined=True)
    fused, = (op for op in ir.parse(lowered.text).walk() if op.name == "linalg.generic")
    assert [site.data for site in fused.attributes["prov.original_sites"]] == ["neg", "first", "second"]


def test_pointwise_fusion_keeps_broadcast_producers_materialized():
    body = """
    %rows = tensor.empty() : tensor<4xf32>
    %a = linalg.generic {indexing_maps = [affine_map<(i) -> (i)>, affine_map<(i) -> (i)>],
        iterator_types = ["parallel"]}
        ins(%x : tensor<4xf32>) outs(%rows : tensor<4xf32>) {
    ^bb0(%input: f32, %out: f32):
        %value = math.exp %input : f32
        linalg.yield %value : f32
    } -> tensor<4xf32>
    %e = tensor.empty() : tensor<4x4xf32>
    %b = linalg.generic {indexing_maps = [affine_map<(i, j) -> (i)>, affine_map<(i, j) -> (i, j)>],
        iterator_types = ["parallel", "parallel"]}
        ins(%a : tensor<4xf32>) outs(%e : tensor<4x4xf32>) {
    ^bb0(%input: f32, %out: f32):
        %value = arith.negf %input : f32
        linalg.yield %value : f32
    } -> tensor<4x4xf32>
    return %b : tensor<4x4xf32>
    """
    prepared = _program(body, "%x: tensor<4xf32>", "tensor<4x4xf32>", ["input"])
    normalized = normalize(prepared)
    assert normalized.rewrites["fuse-pointwise"] == 0
    assert len(_ops(normalized, "linalg.generic")) == 2
    assert _same_values(prepared, normalized, [np.arange(4, dtype=np.float32)])


@pytest.mark.parametrize(("source_map", "consumer_map", "fused"), [(ID, ID, True), (T, ID, False), (T, T, True)])
def test_pointwise_fusion_preserves_linalg_index_coordinates(source_map, consumer_map, fused):
    body = f"""
    %e = tensor.empty() : tensor<4x4xf32>
    %a = linalg.generic {{indexing_maps = [{ID}, {source_map}], iterator_types = ["parallel", "parallel"]}}
        ins(%x : tensor<4x4xf32>) outs(%e : tensor<4x4xf32>) {{
    ^bb0(%input: f32, %out: f32):
        %i = linalg.index 0 : index
        %j = arith.index_cast %i : index to i32
        %position = arith.sitofp %j : i32 to f32
        %value = arith.addf %input, %position : f32
        linalg.yield %value : f32
    }} -> tensor<4x4xf32>
    """
    body += _pointwise("%b", "%a", "arith.negf", "neg", in_map=consumer_map)
    body += "\nreturn %b : tensor<4x4xf32>"
    prepared = _program(body, "%x: tensor<4x4xf32>", "tensor<4x4xf32>", ["input"])
    normalized = normalize(prepared)
    assert normalized.rewrites["fuse-pointwise"] == int(fused)
    assert _same_values(prepared, normalized, [np.arange(16, dtype=np.float32).reshape(4, 4)])


@pytest.mark.parametrize("name", ["prov.int8_conversion", r'"prov\2Eint8_conversion"'])
def test_a_lost_read_conversion_is_refused_under_any_spelling_of_its_name(monkeypatch, name):
    from merlin.compiler import pipeline
    from merlin.compiler.normalize import check as module

    body = _pointwise("%a", "%x", "arith.negf", "neg", attrs="3 : i64") + "\n  return %a : tensor<4x4xf32>"
    prepared = _program(body, "%x: tensor<4x4xf32>, %e: tensor<4x4xf32>", "tensor<4x4xf32>", ["input", "input"])
    prepared.dialects = ()
    kept = SimpleNamespace(text=prepared.prepared_text, bind=lambda arguments: arguments)
    lost = SimpleNamespace(text=kept.text.replace("prov.int8_conversion", "prov.other"), bind=kept.bind)
    assert lost.text != kept.text
    prepared.prepared_text = kept.text.replace("prov.int8_conversion", name)
    monkeypatch.setattr(module, "_arguments", lambda *_: [np.ones((4, 4), np.float32)] * 2)
    for normalized, ok in ((kept, True), (lost, False)):
        differing = [] if ok else [3]
        first, second = check("", prepared, normalized), pipeline.check(Path(), prepared, normalized, normalized.text)
        assert first["ok"] is second["ok"] is ok
        assert first["differing_conversions"] == second["differing_conversions"] == differing


@pytest.mark.parametrize("name", ["fp32", "attention-int8"])
def test_fixture_programs_are_bit_exact(name):
    bundle = open_bundle(FIXTURES / name)
    for program in prepare(bundle):
        before = program.prepared_text
        normalized = normalize(program)
        assert program.prepared_text == before
        result = check(bundle.path, program, normalized)
        assert result["ok"], result
        assert sum(normalized.rewrites.values()) > 0
        assert normalized.record()["prepared_sha256"] == program.prepared_sha256


def test_contraction_discovery_is_unchanged():
    from merlin.compiler.global_opt import discover
    from merlin.contracts import load_design

    design = load_design(Path(__file__).resolve().parents[4] / "examples" / "designs" / "gemmini" / "spec")
    for program in prepare(open_bundle(FIXTURES / "attention-int8")):
        before = discover(design, program.prepared_text)
        after = discover(design, normalize(program).text)
        assert len(after["regions"]) == len(before["regions"]) > 0
