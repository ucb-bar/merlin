"""Weight-side selection preserves orientation and K order in a bounded panel."""

from types import SimpleNamespace

import numpy as np
import pytest

from tests.assertions import raises

from merlin.compiler.frontend import ir
from merlin.testgen.workload import panel as panels


@pytest.mark.parametrize("weight_on_left", (True, False))
def test_bounds_and_transpose(tmp_path, monkeypatch, weight_on_left):
    module = ir.parse("""builtin.module {
      func.func @forward(%a: tensor<3x4xf32>, %b: tensor<4x5xf32>) -> tensor<3x5xf32> {
        %zero = arith.constant 0.0 : f32
        %init = tensor.splat %zero : tensor<3x5xf32>
        %out = linalg.matmul ins(%a, %b : tensor<3x4xf32>, tensor<4x5xf32>)
                             outs(%init : tensor<3x5xf32>) -> tensor<3x5xf32>
        func.return %out : tensor<3x5xf32>
      }
    }""")
    a = np.arange(12, dtype=np.float32).reshape(3, 4)
    b = np.arange(20, dtype=np.float32).reshape(4, 5)
    monkeypatch.setattr(panels, "load_program", lambda *args, **kw: SimpleNamespace(arguments=(a, b)))
    (tmp_path / "bundle.json").write_text("{}")
    kinds = ["parameter", "input"] if weight_on_left else ["input", "parameter"]
    record = SimpleNamespace(arguments=[SimpleNamespace(kind=k) for k in kinds],
                             record={"files": {}, "arguments": [{"kind": k} for k in kinds]})
    bundle = SimpleNamespace(format="fp32", workload="unit", path=tmp_path, manifest={"workload": {}})
    program = SimpleNamespace(module=module, program=record, name="f", prepared_sha256="test")
    lhs, rhs, source = panels.panel_from_program(bundle, program, (2, 3, 2))
    expected = (a[:3, :2] @ b[:2, :2]).T if weight_on_left else a[:2, :2] @ b[:2, :3]
    np.testing.assert_array_equal(lhs @ rhs, expected, strict=True)
    assert source["parent_result_transposed"] == weight_on_left
    assert source["complete_reduction"] is False
    assert source["evaluated_producers"] == {}
    full_a, full_w, source = panels.panel_from_program(bundle, program, (2, 3, 2), full_reduction=True)
    assert source["complete_reduction"] is True
    assert source["model2mlir_parent_check"]["checked_output_elements"] == 6
    np.testing.assert_array_equal((full_a @ full_w)[:2, :3], ((a @ b).T if weight_on_left else a @ b)[:2, :3])
    record.arguments[0].kind = record.arguments[1].kind = "input"
    with raises(ValueError, contains="stored weight"):
        panels.panel_from_program(bundle, program, (2, 3, 2))


def test_fp32_matmul_checks_initializer_and_ssa_edges():
    text = """builtin.module {
      func.func @f(%x: tensor<2x2xf32>) -> tensor<2x2xf32> {
        %zero = arith.constant 0.0 : f32
        %init = tensor.splat %zero : tensor<2x2xf32>
        %out = linalg.matmul ins(%x, %x : tensor<2x2xf32>, tensor<2x2xf32>)
                             outs(%init : tensor<2x2xf32>) -> tensor<2x2xf32>
        func.return %out : tensor<2x2xf32>
      }
    }"""
    product = next(op for op in ir.parse(text).walk() if op.name == "linalg.matmul")
    assert ir.fp32_matmul(product)
    body = product.body.block
    mul, add, _ = body.ops
    add.operands = [mul.result, body.args[1]]
    assert not ir.fp32_matmul(product)
    nonzero = ir.parse(text.replace("constant 0.0", "constant 1.0"))
    assert not ir.fp32_matmul(next(op for op in nonzero.walk() if op.name == "linalg.matmul"))


def test_batched_fp32_product_keeps_the_batch_axis_in_every_map():
    text = """builtin.module {
      func.func @f(%a: tensor<2x3x4xf32>, %b: tensor<2x4x5xf32>) -> tensor<2x3x5xf32> {
        %zero = arith.constant 0.0 : f32
        %init = tensor.splat %zero : tensor<2x3x5xf32>
        %out = linalg.generic {
          indexing_maps = [affine_map<(b, m, n, k) -> (b, m, k)>,
                           affine_map<(b, m, n, k) -> (b, k, n)>,
                           affine_map<(b, m, n, k) -> (b, m, n)>],
          iterator_types = ["parallel", "parallel", "parallel", "reduction"]
        } ins(%a, %b : tensor<2x3x4xf32>, tensor<2x4x5xf32>) outs(%init : tensor<2x3x5xf32>) {
        ^bb0(%x: f32, %y: f32, %acc: f32):
          %term = arith.mulf %x, %y : f32
          %sum = arith.addf %acc, %term : f32
          linalg.yield %sum : f32
        } -> tensor<2x3x5xf32>
        func.return %out : tensor<2x3x5xf32>
      }
    }"""
    product = next(op for op in ir.parse(text).walk() if op.name == "linalg.generic")
    assert ir.fp32_batched_matmul(product)
    wrong = ir.parse(text.replace("(b, k, n)>", "(0, k, n)>"))
    assert not ir.fp32_batched_matmul(next(op for op in wrong.walk() if op.name == "linalg.generic"))
