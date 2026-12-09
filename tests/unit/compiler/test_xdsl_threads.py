"""xDSL implicit builders entered from several threads at once (the grader's worker threads do)."""

from __future__ import annotations

import threading

from xdsl.builder import ImplicitBuilder
from xdsl.dialects import arith
from xdsl.dialects.builtin import IntegerAttr, i32
from xdsl.ir import Block

from merlin.compiler.frontend import ir
from merlin.compiler.ir.xdsl_io import thread_safe_implicit_builders

MATMUL = """
module {
  func.func @forward(%lhs: tensor<12x3xi8>, %rhs: tensor<3x14xi8>) -> tensor<12x14xi32> {
    %zero = arith.constant 0 : i32
    %empty = tensor.empty() : tensor<12x14xi32>
    %initial = linalg.fill ins(%zero : i32) outs(%empty : tensor<12x14xi32>) -> tensor<12x14xi32>
    %result = linalg.generic {
      indexing_maps = [affine_map<(m, n, k) -> (m, k)>, affine_map<(m, n, k) -> (k, n)>,
                       affine_map<(m, n, k) -> (m, n)>],
      iterator_types = ["parallel", "parallel", "reduction"]
    } ins(%lhs, %rhs : tensor<12x3xi8>, tensor<3x14xi8>) outs(%initial : tensor<12x14xi32>) {
    ^bb0(%x: i8, %y: i8, %acc: i32):
      %wide_x = arith.extsi %x : i8 to i32
      %wide_y = arith.extsi %y : i8 to i32
      %product = arith.muli %wide_x, %wide_y : i32
      %next = arith.addi %acc, %product : i32
      linalg.yield %next : i32
    } -> tensor<12x14xi32>
    func.return %result : tensor<12x14xi32>
  }
}
"""


def _constant():
    return arith.ConstantOp(IntegerAttr(1, i32))


def test_overlapping_builders_insert_each_op_once():
    # Unpatched xDSL inserts B's op twice here (A's and B's process-wide hooks chained) and raises.
    assert thread_safe_implicit_builders()
    blocks, errors = {"a": Block(), "b": Block()}, []
    a_inside, b_done = threading.Event(), threading.Event()

    def a():
        try:
            with ImplicitBuilder(blocks["a"]):
                a_inside.set()
                b_done.wait(10)
                _constant()
        except Exception as exc:  # noqa: BLE001 - reported below
            errors.append(exc)

    def b():
        a_inside.wait(10)
        try:
            with ImplicitBuilder(blocks["b"]):
                _constant()
        except Exception as exc:  # noqa: BLE001 - reported below
            errors.append(exc)
        finally:
            b_done.set()

    threads = [threading.Thread(target=a), threading.Thread(target=b)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(20)
    assert errors == []
    assert [len(list(block.ops)) for block in blocks.values()] == [1, 1]
    assert _constant().parent is None  # outside any builder an op stays detached


def test_concurrent_parses_of_named_linalg_ops():
    # Each parse builds linalg.fill's hidden region in an implicit builder.
    assert thread_safe_implicit_builders()
    errors = []

    def work():
        for _ in range(25):
            try:
                ir.parse(MATMUL).verify()
            except Exception as exc:  # noqa: BLE001 - reported below
                errors.append(f"{type(exc).__name__}: {exc}")

    threads = [threading.Thread(target=work) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(120)
    assert errors == []


def test_install_is_idempotent():
    from xdsl.ir import Operation

    assert thread_safe_implicit_builders()
    installed = Operation.__post_init__
    assert thread_safe_implicit_builders()
    with ImplicitBuilder(Block()):
        _constant()
    assert Operation.__post_init__ is installed
