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
      ins({source} : tensor<4x4xf32>) outs({out} : tensor<4x4xf32>) attrs = {{"prov.op" = "{prov}"{extra}}} {{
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


@pytest.mark.parametrize("shape,perm,removed", [
    ("1x1x4", (1, 0, 2), True), ("4x4x1", (1, 0, 2), False),
])
def test_transpose_same_shape_checks_dense_element_order(shape, perm, removed):
    typ = f"tensor<{shape}xf32>"
    body = f"""
  %out = tensor.empty() : {typ}
  %t = linalg.transpose ins(%v : {typ}) outs(%out : {typ}) permutation = {list(perm)}
  return %t : {typ}"""
    prepared = _program(body, f"%v: {typ}", typ, ["input"])
    normalized = normalize(prepared)
    assert len(_ops(normalized, "linalg.transpose")) == int(not removed)
    dims = tuple(map(int, shape.split("x")))
    source = np.arange(np.prod(dims), dtype=np.float32).reshape(dims)
    assert _same_values(prepared, normalized, [source])


def test_read_only_common_operations_keep_semantics_and_verifier_anchors():
    from xdsl.dialects import arith
    from xdsl.dialects.builtin import StringAttr, i32

    from merlin.compiler.normalize.cse import common_pure_operations

    arg, other = (arith.ConstantOp.from_int_and_width(n, i32) for n in (3, 4))
    first, duplicate, anchored, alternate = (arith.AddiOp(arg, arg) for _ in range(4))
    first.attributes["frontend.site"] = StringAttr("first")
    duplicate.attributes["frontend.site"] = StringAttr("second")
    anchored.attributes["prov.int8_conversion"] = StringAttr("verify")
    alternate.attributes["numerical_policy"] = StringAttr("different")
    other_input = arith.AddiOp(arg, other)
    ops = [first, duplicate, anchored, alternate, other_input]
    assert list(common_pure_operations(ops)) == []
    assert list(common_pure_operations(ops, location_attributes=("frontend.site",))) == [(duplicate, first)]
    assert duplicate.operands[0] is arg.result


@pytest.mark.parametrize("escapes", [False, True])
def test_fold_private_scalar_transpose_reads(escapes):
    from xdsl.dialects.builtin import DenseArrayBase, IndexType, TensorType, i32, i64
    from xdsl.dialects.func import FuncOp, ReturnOp
    from xdsl.dialects.linalg.ops import TransposeOp
    from xdsl.dialects.tensor import EmptyOp, ExtractOp
    from xdsl.ir import Block, Region

    from merlin.compiler.normalize.weights import fold_extract_permutations

    src, dst = TensorType(i32, (2, 3, 4)), TensorType(i32, (4, 2, 3))
    args = [src, IndexType(), IndexType(), IndexType()]
    b = Block(arg_types=args)
    empty = EmptyOp([], dst)
    transpose = TransposeOp(b.args[0], empty.tensor, DenseArrayBase.from_list(i64, [2, 0, 1]), dst)
    index = list(b.args[1:])
    first = ExtractOp(transpose.results[0], index, i32)
    second = ExtractOp(transpose.results[0], list(reversed(index)), i32)
    results = [first.result, second.result]
    if escapes:
        results.append(transpose.results[0])
    b.add_ops([empty, transpose, first, second, ReturnOp(*results)])
    function = FuncOp.from_region("forward", args, [v.type for v in results], Region(b))
    function.verify()
    assert fold_extract_permutations(function) == int(not escapes)
    function.verify()
    if escapes:
        assert first.tensor is transpose.results[0] and second.tensor is transpose.results[0]
    else:
        assert list(first.operands) == [b.args[i] for i in (0, 2, 3, 1)]
        assert list(second.operands) == [b.args[i] for i in (0, 2, 1, 3)]
        assert list(b.ops) == [first, second, b.last_op]
