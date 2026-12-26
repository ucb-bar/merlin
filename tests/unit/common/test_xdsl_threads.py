"""xDSL implicit builders entered from several threads at once (the grader's worker threads do)."""

from __future__ import annotations

import threading

from xdsl.builder import ImplicitBuilder
from xdsl.dialects import arith
from xdsl.dialects.builtin import DenseArrayBase, IntegerAttr, TensorType, i8, i32, i64
from xdsl.dialects.linalg.ops import TransposeOp
from xdsl.dialects.tensor import EmptyOp
from xdsl.ir import Block

from merlin.common.xdsl_parse import thread_safe_implicit_builders
from merlin.compiler.frontend import ir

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


def test_a_locked_parse_and_an_op_built_outside_a_parse():
    # ir.parse holds the parser lock while it builds linalg.fill's hidden region. A pass that creates
    # linalg.transpose with its constructor enters an implicit builder too, and takes no lock.
    assert thread_safe_implicit_builders()
    errors, parsed = [], threading.Event()

    def parse():
        for _ in range(5):
            try:
                ir.parse(MATMUL).verify()
            except Exception as exc:  # noqa: BLE001 - reported below
                errors.append(f"parse: {type(exc).__name__}: {exc}")

    def build():
        source, result = TensorType(i8, [2, 3]), TensorType(i8, [3, 2])
        while not parsed.is_set():
            try:
                value, empty = EmptyOp([], source).tensor, EmptyOp([], result).tensor
                transpose = TransposeOp(value, empty, DenseArrayBase.from_list(i64, [1, 0]), result)
            except Exception as exc:  # noqa: BLE001 - reported below
                errors.append(f"build: {type(exc).__name__}: {exc}")
                continue
            if len(list(transpose.regions[0].block.ops)) != 1:  # the yield was dropped without an error
                errors.append("build: linalg.transpose lost its body")

    parsers = [threading.Thread(target=parse) for _ in range(2)]
    builders = [threading.Thread(target=build) for _ in range(2)]
    for t in parsers + builders:
        t.start()
    for t in parsers:
        t.join(120)
    parsed.set()
    for t in builders:
        t.join(20)
    assert errors[:5] == []


def test_install_is_idempotent():
    from xdsl.ir import Operation

    assert thread_safe_implicit_builders()
    installed = Operation.__post_init__
    assert thread_safe_implicit_builders()
    with ImplicitBuilder(Block()):
        _constant()
    assert Operation.__post_init__ is installed
