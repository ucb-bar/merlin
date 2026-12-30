"""A spatial mean with nonzero input offset and a single signed output grid."""

import json

import numpy as np
import pytest

from merlin.compiler.frontend import ir
from merlin.compiler.frontend.prepare import FrontendProgram
from merlin.compiler.global_opt.quantized_mean import exact_gain, rewrite_module
from merlin.compiler.normalize import normalize
from merlin.compiler.normalize.canonical import eliminate_dead
from merlin.compiler.pipeline import check
from merlin.verification import reference


MEAN = """
#image = affine_map<(b,c,h,w) -> (b,c,h,w)>
#scalar = affine_map<(b,c,h,w) -> ()>
#out = affine_map<(b,c) -> (b,c)>
#broadcast = affine_map<(b,c) -> ()>
#unit = affine_map<() -> ()>
module {
  func.func @forward(%x: tensor<2x3x1x5xi8>) -> tensor<2x3xi8> {
    %lo = arith.constant -128.0 : f32
    %hi = arith.constant 127.0 : f32
    %offset = arith.constant -128 : i64
    %zero = arith.constant 0 : i64
    %fzero = arith.constant 0.0 : f32
    %scale = arith.constant 1.0 : f32
    %n = arith.constant 5.0 : f32
    %from = tensor.splat %offset : tensor<i64>
    %to = tensor.splat %zero : tensor<i64>
    %s = tensor.splat %scale : tensor<f32>
    %empty = tensor.empty() : tensor<2x3x1x5xf32>
    %decoded = linalg.generic {indexing_maps = [#image,#scalar,#scalar,#image],
        iterator_types = ["parallel","parallel","parallel","parallel"]}
        ins(%x,%s,%from : tensor<2x3x1x5xi8>, tensor<f32>, tensor<i64>)
        outs(%empty : tensor<2x3x1x5xf32>) {
      ^bb0(%a: i8, %b: f32, %z: i64, %dst: f32):
        %i = arith.sitofp %a : i8 to f32
        %j = arith.sitofp %z : i64 to f32
        %center = arith.subf %i, %j : f32
        %v = arith.mulf %center, %b : f32
        linalg.yield %v : f32
    } -> tensor<2x3x1x5xf32>
    %init = tensor.splat %fzero : tensor<2x3xf32>
    %sum = "linalg.reduce"(%decoded, %init) <{dimensions = array<i64: 2, 3>}> ({
      ^bb0(%a: f32, %b: f32):
        %v = arith.addf %a, %b : f32
        linalg.yield %v : f32
    }) : (tensor<2x3x1x5xf32>, tensor<2x3xf32>) -> tensor<2x3xf32>
    %count = tensor.splat %n : tensor<2x3xf32>
    %mean = linalg.generic {indexing_maps = [#out,#out,#out], iterator_types = ["parallel","parallel"]}
        ins(%sum,%count : tensor<2x3xf32>, tensor<2x3xf32>) outs(%init : tensor<2x3xf32>) {
      ^bb0(%a: f32, %b: f32, %dst: f32):
        %v = arith.divf %a, %b : f32
        linalg.yield %v : f32
    } -> tensor<2x3xf32>
    %inv = linalg.generic {indexing_maps = [#unit,#unit], iterator_types = []}
        ins(%s : tensor<f32>) outs(%s : tensor<f32>) {
      ^bb0(%a: f32, %dst: f32):
        %one = arith.constant 1.0 : f32
        %v = arith.divf %one, %a : f32
        linalg.yield %v : f32
    } -> tensor<f32>
    %dest = tensor.empty() : tensor<2x3xi8>
    %q = linalg.generic {indexing_maps = [#out,#broadcast,#broadcast,#out], iterator_types = ["parallel","parallel"]}
        ins(%mean,%inv,%to : tensor<2x3xf32>, tensor<f32>, tensor<i64>) outs(%dest : tensor<2x3xi8>) {
      ^bb0(%a: f32, %b: f32, %z: i64, %dst: i8):
        %scaled = arith.mulf %a, %b : f32
        %rnd = math.roundeven %scaled : f32
        %j = arith.sitofp %z : i64 to f32
        %shifted = arith.addf %rnd, %j : f32
        %low = arith.maximumf %shifted, %lo : f32
        %high = arith.minimumf %low, %hi : f32
        %ok = arith.cmpf ord, %high, %high : f32
        %v = arith.select %ok, %high, %fzero : f32
        %byte = arith.fptosi %v : f32 to i8
        linalg.yield %byte : i8
    } -> tensor<2x3xi8>
    return %q : tensor<2x3xi8>
  }
}
"""


def test_spatial_mean_becomes_one_biased_dot():
    source = ir.parse(MEAN)
    module = source.clone()
    result = rewrite_module(module)
    assert result["rewrites"] == 1 and result["details"][0]["bias"] == 640
    eliminate_dead(ir.entry_function(module))
    module.verify()
    assert sum(ir.integer_contraction(op) for op in ir.entry_function(module).body.block.ops) == 1
    x = np.random.default_rng(42).integers(-128, 128, (2, 3, 1, 5), dtype=np.int8)
    x[0, 0], x[1, 0] = -128, 127
    expected = np.rint((x.astype(np.float32) + 128).mean((2, 3))).clip(-128, 127).astype(np.int8)
    for program in (source, module):
        np.testing.assert_array_equal(reference.evaluate(program, [x])[0], expected)


def test_mean_after_pointwise_fusion(tmp_path):
    prepared = FrontendProgram.from_prepared_ir("forward", MEAN)
    normalized = normalize(prepared)
    assert normalized.rewrites["fuse-pointwise"] == 1
    module = normalized.module.clone()
    assert rewrite_module(module)["rewrites"] == 1
    eliminate_dead(ir.entry_function(module))
    module.verify()

    # Exercise both saturation and ordinary rounding on the normalized path.
    x = np.arange(30, dtype=np.int8).reshape(2, 3, 1, 5) - 97
    x[0, 1, 0, 0] += 4
    x[1, 1, 0, 0] += 1
    x[0, 0], x[1, 0] = -128, 127
    expected = np.rint((x.astype(np.float32) + 128).mean((2, 3))).clip(-128, 127).astype(np.int8)
    np.testing.assert_array_equal(reference.evaluate(module, [x])[0], expected)
    np.savez(tmp_path / "inputs.npz", x=x)
    record = {"name": "forward", "dir": ".", "arguments": [{"source": "inputs.npz", "key": "x"}]}
    (tmp_path / "bundle.json").write_text(json.dumps({"programs": [record]}))
    assert check(tmp_path, prepared, normalized, ir.print_generic(module))["ok"]


@pytest.mark.parametrize("old,new", [("5.0 :", "6.0 :"), ("-128 : i64", "0 : i64"),
                                      ("roundeven", "floor"), ("subf %i, %j", "subf %j, %i"),
                                      ("divf %a, %b", "divf %b, %a")])
def test_mean_refuses_changes_to_the_scalar_law(old, new):
    source = MEAN.replace(old, new)
    assert source != MEAN
    assert rewrite_module(ir.parse(source))["rewrites"] == 0
    normalized = normalize(FrontendProgram.from_prepared_ir("forward", source))
    assert rewrite_module(normalized.module)["rewrites"] == 0


def test_possible_rounding_boundary_keeps_float_reduction():
    assert exact_gain(2, 1., -128, 1.) is None
    assert exact_gain(3, 1., -128, 1.) is not None
