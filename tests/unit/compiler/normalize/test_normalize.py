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


def test_a_stored_weight_reaches_its_bound_layout_through_reshapes():
    # A convolution kernel read as a product's rhs: permute, flatten, regroup, transpose.
    body = """
  %e4 = tensor.empty() : tensor<2x3x3x4xf32>
  %p = linalg.transpose ins(%w : tensor<2x4x3x3xf32>) outs(%e4 : tensor<2x3x3x4xf32>) permutation = [0, 2, 3, 1]
  %f = tensor.collapse_shape %p [[0, 1, 2, 3]] : tensor<2x3x3x4xf32> into tensor<72xf32>
  %r = tensor.expand_shape %f [[0, 1]] output_shape [2, 36] : tensor<72xf32> into tensor<2x36xf32>
  %e2 = tensor.empty() : tensor<36x2xf32>
  %b = linalg.transpose ins(%r : tensor<2x36xf32>) outs(%e2 : tensor<36x2xf32>) permutation = [1, 0]
  %z = arith.constant 0.0 : f32
  %acc = tensor.splat %z : tensor<5x2xf32>
  %m = linalg.matmul ins(%x, %b : tensor<5x36xf32>, tensor<36x2xf32>) outs(%acc : tensor<5x2xf32>) -> tensor<5x2xf32>
  return %m : tensor<5x2xf32>"""
    prepared = _program(body, "%x: tensor<5x36xf32>, %w: tensor<2x4x3x3xf32>", "tensor<5x2xf32>",
                        ["input", "parameter"])
    normalized = normalize(prepared)
    assert [layout.record() for layout in normalized.layouts] == [
        {"argument": 1, "name": "a1", "steps": [{"transpose": [0, 2, 3, 1]}, {"reshape": [2, 36]},
                                                {"transpose": [1, 0]}],
         "stored_shape": [2, 4, 3, 3], "bound_shape": [36, 2]}]
    assert not _ops(normalized, "linalg.transpose")
    rng = np.random.default_rng(2)
    x, w = rng.standard_normal((5, 36)).astype(np.float32), rng.standard_normal((2, 4, 3, 3)).astype(np.float32)
    assert np.array_equal(normalized.bind([x, w])[1], w.transpose(0, 2, 3, 1).reshape(2, 36).T)
    assert _same_values(prepared, normalized, [x, w])


def test_a_permutation_moved_onto_a_bound_weight_continues_its_layout():
    # Normalization binds the kernel's reshape and transpose; propagation then carries a later
    # transpose up a pointwise op onto the bound weight, and binding again composes the two.
    from dataclasses import replace

    from merlin.compiler.global_opt.layout import propagation
    from merlin.compiler.normalize.canonical import canonicalize, eliminate_dead
    from merlin.compiler.normalize.cse import eliminate_common
    from merlin.compiler.normalize.weights import bind_weight_layouts, compose_layouts

    same = "affine_map<(d0, d1, d2) -> (d0, d1, d2)>"
    body = f"""
  %r = tensor.expand_shape %w [[0], [1, 2]] output_shape [4, 2, 3] : tensor<4x6xf32> into tensor<4x2x3xf32>
  %e = tensor.empty() : tensor<4x3x2xf32>
  %p = linalg.transpose ins(%r : tensor<4x2x3xf32>) outs(%e : tensor<4x3x2xf32>) permutation = [0, 2, 1]
  %n = linalg.generic {{indexing_maps = [{same}, {same}], iterator_types = ["parallel", "parallel", "parallel"]}}
      ins(%p : tensor<4x3x2xf32>) outs(%e : tensor<4x3x2xf32>) {{
  ^bb0(%i: f32, %o: f32):
    %v = arith.negf %i : f32
    linalg.yield %v : f32
  }} -> tensor<4x3x2xf32>
  %et = tensor.empty() : tensor<2x4x3xf32>
  %t = linalg.transpose ins(%n : tensor<4x3x2xf32>) outs(%et : tensor<2x4x3xf32>) permutation = [2, 0, 1]
  return %t : tensor<2x4x3xf32>"""
    prepared = _program(body, "%x: tensor<2x4x3xf32>, %w: tensor<4x6xf32>", "tensor<2x4x3xf32>",
                        ["input", "parameter"])
    normalized = normalize(prepared)
    assert [layout.steps for layout in normalized.layouts] == [(("reshape", (4, 2, 3)), ("transpose", (0, 2, 1)))]
    report = propagation.rewrite_module(normalized.module, stored_arguments=frozenset({1}))
    assert report.kept == 1  # the transpose ends on the stored weight, so it counts as removed
    function = ir.entry_function(normalized.module)
    for clean in (canonicalize, eliminate_common, eliminate_dead):  # the pipeline's cleanup
        clean(function)
    bound = bind_weight_layouts(function, {0: "input", 1: "parameter"}, {0: "a0", 1: "a1"})
    layouts = compose_layouts(normalized.layouts, bound)
    assert [layout.record() for layout in layouts] == [
        {"argument": 1, "name": "a1", "steps": [{"reshape": [4, 2, 3]}, {"transpose": [1, 0, 2]}],
         "stored_shape": [4, 6], "bound_shape": [2, 4, 3]}]
    assert not _ops(normalized, "linalg.transpose")
    rng = np.random.default_rng(3)
    x, w = rng.standard_normal((2, 4, 3)).astype(np.float32), rng.standard_normal((4, 6)).astype(np.float32)
    final = replace(normalized, text=ir.print_generic(normalized.module), layouts=layouts)
    assert _same_values(prepared, final, [x, w])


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
