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


@pytest.mark.parametrize("factors,products", [(("0.1", "-2.65"), 0), (("3.0e+38", "10.0"), 1), (("0.1", "%i"), 1)])
def test_a_finite_product_of_two_literals_folds(factors, products):
    left, right = factors
    literal = "" if right == "%i" else f"%k = arith.constant {right} : f32\n    "
    body = f"""
  %l = arith.constant {left} : f32
  %s = tensor.splat %l : tensor<4x4xf32>
  %e = tensor.empty() : tensor<4x4xf32>
  %y = linalg.generic {{indexing_maps = [{ID}, {ID}, {ID}], iterator_types = ["parallel", "parallel"]}}
      ins(%x, %s : tensor<4x4xf32>, tensor<4x4xf32>) outs(%e : tensor<4x4xf32>) {{
  ^bb0(%i: f32, %f: f32, %o: f32):
    {literal}%p = arith.mulf %f, {"%i" if right == "%i" else "%k"} : f32
    %r = arith.addf %i, %p : f32
    linalg.yield %r : f32
  }} -> tensor<4x4xf32>
  return %y : tensor<4x4xf32>"""
    prepared = _program(body, "%x: tensor<4x4xf32>", "tensor<4x4xf32>", ["input"])
    normalized = normalize(prepared)
    assert normalized.text.count('"arith.mulf"') == products
    assert _same_values(prepared, normalized, [np.random.default_rng(0).normal(size=(4, 4)).astype(np.float32)])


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


def test_stored_filters_move_to_the_order_their_product_reads():
    """``flatten(W).T`` needs no work per inference once the filter axis of ``W`` is stored last."""
    body = """
  %e4 = tensor.empty() : tensor<3x2x1x5xf32>
  %ohwi = linalg.transpose ins(%w : tensor<3x5x2x1xf32>) outs(%e4 : tensor<3x2x1x5xf32>) permutation = [0, 2, 3, 1]
  %flat = tensor.collapse_shape %ohwi [[0, 1, 2, 3]] : tensor<3x2x1x5xf32> into tensor<30xf32>
  %rows = tensor.expand_shape %flat [[0, 1]] output_shape [3, 10] : tensor<30xf32> into tensor<3x10xf32>
  %e2 = tensor.empty() : tensor<10x3xf32>
  %rhs = linalg.transpose ins(%rows : tensor<3x10xf32>) outs(%e2 : tensor<10x3xf32>) permutation = [1, 0]
  %z = arith.constant 0.0 : f32
  %acc = tensor.splat %z : tensor<4x3xf32>
  %m = linalg.matmul ins(%x, %rhs : tensor<4x10xf32>, tensor<10x3xf32>) outs(%acc : tensor<4x3xf32>) -> tensor<4x3xf32>
  return %m : tensor<4x3xf32>"""
    signature = "%x: tensor<4x10xf32>, %w: tensor<3x5x2x1xf32>"
    rng = np.random.default_rng(2)
    x, w = rng.standard_normal((4, 10)).astype(np.float32), rng.standard_normal((3, 5, 2, 1)).astype(np.float32)
    prepared = _program(body, signature, "tensor<4x3xf32>", ["input", "parameter"])
    normalized = normalize(prepared)
    layout, = normalized.layouts
    assert (layout.permutation, layout.stored_shape, layout.bound_shape) == ((2, 3, 1, 0), (3, 5, 2, 1), (2, 1, 5, 3))
    assert not _ops(normalized, "linalg.transpose")
    assert _same_values(prepared, normalized, [x, w])
    session = normalize(_program(body, signature, "tensor<4x3xf32>", ["input", "input"]))
    assert not session.layouts and len(_ops(session, "linalg.transpose")) == 2
    labels = '{prov.arg_name = "a1", prov.arg_kind = "parameter"}'  # a program cut from a model has no manifest
    alone = _program(body, f"{signature} {labels}", "tensor<4x3xf32>", [])
    alone.program = None
    assert normalize(alone).layouts == normalized.layouts


def test_stored_convolution_filters_are_bound_last():
    """The program names the order it reads, so the device call takes the stored tensor as it is."""
    dims = "(d0, d1, d2, d3, d4, d5, d6)"
    maps = ", ".join(f"affine_map<{dims} -> {results}>" for results in (
        "(d0, d4, d2 + d5, d3 + d6)", "(d1, d4, d5, d6)", "(d0, d1, d2, d3)"))
    body = f"""
  %z = arith.constant 0 : i32
  %acc = tensor.splat %z : tensor<1x3x3x4xi32>
  %m = linalg.generic {{indexing_maps = [{maps}],
      iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction", "reduction", "reduction"]}}
      ins(%x, %w : tensor<1x5x4x4xi8>, tensor<3x5x2x1xi8>) outs(%acc : tensor<1x3x3x4xi32>) {{
  ^bb0(%a: i8, %b: i8, %c: i32):
    %l = arith.extsi %a : i8 to i32
    %r = arith.extsi %b : i8 to i32
    %p = arith.muli %l, %r : i32
    %s = arith.addi %c, %p : i32
    linalg.yield %s : i32
  }} -> tensor<1x3x3x4xi32>
  return %m : tensor<1x3x3x4xi32>"""
    signature = "%x: tensor<1x5x4x4xi8>, %w: tensor<3x5x2x1xi8>"
    prepared = _program(body, signature, "tensor<1x3x3x4xi32>", ["input", "parameter"])
    normalized = normalize(prepared)
    layout, = normalized.layouts
    assert (layout.permutation, layout.stored_shape, layout.bound_shape) == ((2, 3, 1, 0), (3, 5, 2, 1), (2, 1, 5, 3))
    rng = np.random.default_rng(3)
    x, w = (rng.integers(-128, 128, shape, np.int8) for shape in ((1, 5, 4, 4), (3, 5, 2, 1)))
    assert _same_values(prepared, normalized, [x, w])
    again = normalize(SimpleNamespace(**{**vars(prepared), "prepared_text": normalized.text}))
    assert not again.layouts and again.text == normalized.text
    assert not normalize(_program(body, signature, "tensor<1x3x3x4xi32>", ["input", "input"])).layouts


@pytest.mark.parametrize("fill, kernel, narrowed", [
    (-2147483648, 3, True), (-128, 3, True),
    (-127, 3, False),        # padding could win over an element
    (-2147483648, 1, False),  # a window at the border holds only padding, whose low byte is 0
])
def test_a_pool_of_widened_integers_runs_in_their_own_type(fill, kernel, narrowed):
    same = "affine_map<(a, b, c, d) -> (a, b, c, d)>"
    out = (7 - kernel) // 2 + 1
    cast = """linalg.generic {{indexing_maps = [{0}, {0}], iterator_types = ["parallel", "parallel", "parallel", "parallel"]}}
      ins({1} : tensor<{2}x{3}>) outs({4} : tensor<{2}x{5}>) {{ ^bb0(%i: {3}, %o: {5}):
        %n = arith.{6} %i : {3} to {5}
        linalg.yield %n : {5} }} -> tensor<{2}x{5}>""".format
    body = f"""
  %e0 = tensor.empty() : tensor<1x2x5x5xi32>
  %e1 = tensor.empty() : tensor<{kernel}x{kernel}xi32>
  %e2 = tensor.empty() : tensor<1x2x{out}x{out}xi8>
  %low = arith.constant {fill} : i32
  %around = tensor.splat %low : tensor<1x2x7x7xi32>
  %start = tensor.splat %low : tensor<1x2x{out}x{out}xi32>
  %wide = {cast(same, "%x", "1x2x5x5", "i8", "%e0", "i32", "extsi")}
  %pad = tensor.insert_slice %wide into %around[0, 0, 1, 1] [1, 2, 5, 5] [1, 1, 1, 1] : tensor<1x2x5x5xi32> into tensor<1x2x7x7xi32>
  %pool = linalg.generic {{indexing_maps = [affine_map<(a, b, c, d, e, f) -> (a, b, c * 2 + e, d * 2 + f)>,
        affine_map<(a, b, c, d, e, f) -> (e, f)>, affine_map<(a, b, c, d, e, f) -> (a, b, c, d)>],
      iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction", "reduction"]}}
      ins(%pad, %e1 : tensor<1x2x7x7xi32>, tensor<{kernel}x{kernel}xi32>) outs(%start : tensor<1x2x{out}x{out}xi32>) {{
    ^bb0(%i: i32, %k: i32, %o: i32):
      %n = arith.maxsi %i, %o : i32
      linalg.yield %n : i32 }} -> tensor<1x2x{out}x{out}xi32>
  %r = {cast(same, "%pool", f"1x2x{out}x{out}", "i32", "%e2", "i8", "trunci")}
  return %r : tensor<1x2x{out}x{out}xi8>"""
    prepared = _program(body, "%x: tensor<1x2x5x5xi8>", f"tensor<1x2x{out}x{out}xi8>", ["input"])
    normalized = normalize(prepared)
    assert normalized.rewrites["narrow-max-pools"] == narrowed
    assert ("arith.extsi" not in normalized.text) == narrowed
    for x in (np.full((1, 2, 5, 5), -128, np.int8), np.random.default_rng(0).integers(-128, 128, (1, 2, 5, 5), np.int8)):
        assert _same_values(prepared, normalized, [x])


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
    program = FrontendProgram.from_prepared_ir("main", source.prepared_text)
    plan = {"schema": "merlin.plan", "placement": {"trace_origins": True}}
    fused, = (op for op in ir.parse(lower_prepared(program, [], plan, outlined=True).text).walk()
              if op.name == "linalg.generic")
    assert [site.data for site in fused.attributes["prov.original_sites"]] == ["neg", "first", "second"]
    # Without the request a program keeps the sites that it had before.
    fused, = (op for op in ir.parse(lower_prepared(program, [], outlined=True).text).walk()
              if op.name == "linalg.generic")
    assert len(fused.attributes["prov.original_sites"]) < 3


def test_channel_broadcast_composes_with_a_permuted_use():
    body = f"""
    %e = tensor.empty() : tensor<4x4xf32>
    %a = linalg.generic {{indexing_maps = [{ID}, affine_map<(i, j) -> (i, 0)>, {ID}],
        iterator_types = ["parallel", "parallel"]}}
        ins(%x, %bias : tensor<4x4xf32>, tensor<4x1xf32>) outs(%e : tensor<4x4xf32>) {{
    ^bb0(%v: f32, %b: f32, %out: f32):
        %sum = arith.addf %v, %b : f32
        linalg.yield %sum : f32
    }} -> tensor<4x4xf32>"""
    body += _pointwise("%b", "%a", "arith.negf", "neg", in_map=T)
    source = _program(body + "\n  return %b : tensor<4x4xf32>", "%x: tensor<4x4xf32>, %bias: tensor<4x1xf32>",
                      "tensor<4x4xf32>", ["input", "input"])
    result = normalize(source)
    assert result.rewrites["fuse-pointwise"] == 1
    x = np.arange(16, dtype=np.float32).reshape(4, 4)
    bias = np.array([[3], [-7], [1], [4]], dtype=np.float32)
    value, = reference.evaluate(reference.parse(result.text), result.bind([x, bias]))
    np.testing.assert_array_equal(value, -(x + bias).T)


@pytest.mark.parametrize(("shape", "read"), [((4,), "i"), ((4, 1), "i, 0")])
def test_pointwise_fusion_keeps_broadcast_producers_materialized(shape, read):
    rows = "tensor<" + "x".join(map(str, shape)) + "xf32>"
    axes = "i" if len(shape) == 1 else "i, j"
    identity = f"affine_map<({axes}) -> ({axes})>"
    loops = ', '.join(['"parallel"'] * len(shape))
    body = f"""
    %rows = tensor.empty() : {rows}
    %a = linalg.generic {{indexing_maps = [{identity}, {identity}],
        iterator_types = [{loops}]}}
        ins(%x : {rows}) outs(%rows : {rows}) {{
    ^bb0(%input: f32, %out: f32):
        %value = math.exp %input : f32
        linalg.yield %value : f32
    }} -> {rows}
    %e = tensor.empty() : tensor<4x4xf32>
    %b = linalg.generic {{indexing_maps = [affine_map<(i, j) -> ({read})>, {ID}],
        iterator_types = ["parallel", "parallel"]}}
        ins(%a : {rows}) outs(%e : tensor<4x4xf32>) {{
    ^bb0(%input: f32, %out: f32):
        %value = arith.negf %input : f32
        linalg.yield %value : f32
    }} -> tensor<4x4xf32>
    return %b : tensor<4x4xf32>
    """
    prepared = _program(body, f"%x: {rows}", "tensor<4x4xf32>", ["input"])
    normalized = normalize(prepared)
    assert normalized.rewrites["fuse-pointwise"] == 0
    assert len(_ops(normalized, "linalg.generic")) == 2
    assert _same_values(prepared, normalized, [np.arange(4, dtype=np.float32).reshape(shape)])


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


def test_a_short_float_has_to_keep_its_bits(monkeypatch):
    """NumPy does not count BF16 as floating, but one NaN equals another there too."""
    from merlin.compiler import pipeline
    from merlin.compiler.normalize import check as module

    body = _pointwise("%a", "%x", "arith.negf", "neg") + "\n  return %a : tensor<4x4xf32>"
    prepared = _program(body.replace("f32", "bf16"), "%x: tensor<4x4xbf16>, %e: tensor<4x4xbf16>", "tensor<4x4xbf16>",
                        ["input", "input"])
    prepared.dialects = ()
    x = np.append(np.ones(15), np.nan).reshape(4, 4).astype(reference.storage_dtype("bf16"))
    monkeypatch.setattr(module, "_arguments", lambda *_: [x, x])
    for near, ok in ((x, True), (np.where(np.arange(16).reshape(4, 4) == 3, np.nextafter(x, x * 2), x), False)):
        normalized = SimpleNamespace(text=prepared.prepared_text, bind=lambda arguments, near=near: [near, x])
        assert check("", prepared, normalized)["ok"] is ok
        assert pipeline.check(Path(), prepared, normalized, normalized.text)["ok"] is ok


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
    from merlin.compiler.discovery import discover
    from merlin.contracts import load_design

    design = load_design(Path(__file__).resolve().parents[4] / "examples" / "designs" / "gemmini" / "spec")
    for program in prepare(open_bundle(FIXTURES / "attention-int8")):
        before = discover(design, program.prepared_text)
        after = discover(design, normalize(program).text)
        assert len(after["regions"]) == len(before["regions"]) > 0
