"""Pure elementwise tensor CSE shares only identical scalar programs over identical SSA operands."""

import pytest
from xdsl.dialects import arith, builtin, func, math, tensor
from xdsl.dialects.linalg import ops
from xdsl.dialects.linalg.attrs import IteratorTypeAttr
from xdsl.ir import Block, Region
from xdsl.ir.affine import AffineMap

from merlin.llvmlower.tensor_provenance_cse import deduplicate_tensor_preparation, rewrite_text

F32 = builtin.f32


def function(arg_types, name="forward"):
    block = Block(arg_types=arg_types)
    f = func.FuncOp(name, (arg_types, []), Region(block))
    return builtin.ModuleOp([f]), f, block


def generic(block, inputs, out_type, body, label, *, maps=None, iterators=None, destination=None):
    """Append a linalg.generic whose scalar body is built by ``body(scalar_block) -> [ops]``."""
    rank = len(out_type.get_shape())
    if destination is None:
        empty = tensor.EmptyOp((), out_type)
        block.add_op(empty)
        destination = empty.tensor
    scalar = Block(arg_types=[*(v.type.element_type for v in inputs), out_type.element_type])
    scalar.add_ops(body(scalar))
    op = ops.GenericOp(list(inputs), [destination], Region(scalar),
                       [builtin.AffineMapAttr(m) for m in (maps or [AffineMap.identity(rank)] * (len(inputs) + 1))],
                       iterators or [IteratorTypeAttr.parallel()] * rank, [out_type])
    op.attributes["prov.source_node_ids"] = builtin.ArrayAttr([builtin.StringAttr(label)])
    block.add_op(op)
    return op


def add_constant(value):
    def body(scalar):
        constant = arith.ConstantOp(builtin.FloatAttr(value, F32))
        add = arith.AddfOp(scalar.args[0], constant)
        return [constant, add, ops.YieldOp(add)]
    return body


def observe(module, block, *values):
    """Keep values live through an opaque consumer, outside the return cone."""
    module.body.block.add_op(func.FuncOp.external("observe", [v.type for v in values], []))
    call = func.CallOp("observe", list(values), [])
    block.add_ops([call, func.ReturnOp()])
    return call


@pytest.mark.parametrize("shape", [[5], [1, 9], [7, 3], [2, 3, 4]])
def test_identical_elementwise_generics_merge_at_every_rank_and_tail_shape(shape):
    typ = builtin.TensorType(F32, shape)
    module, _, block = function([typ])
    a = generic(block, [block.args[0]], typ, add_constant(0.5), "first")
    b = generic(block, [block.args[0]], typ, add_constant(0.5), "second")
    call = observe(module, block, a.results[0], b.results[0])
    assert deduplicate_tensor_preparation(module, pure_elementwise=True) == {"linalg.generic": 1}
    assert tuple(call.operands) == (a.results[0], a.results[0])
    assert [x.data for x in a.attributes["prov.source_node_ids"]] == ["first", "second"]
    assert deduplicate_tensor_preparation(module, pure_elementwise=True) == {}


def test_default_selection_keeps_elementwise_generics_separate():
    typ = builtin.TensorType(F32, [7, 3])
    module, _, block = function([typ])
    a = generic(block, [block.args[0]], typ, add_constant(0.5), "first")
    b = generic(block, [block.args[0]], typ, add_constant(0.5), "second")
    call = observe(module, block, a.results[0], b.results[0])
    assert deduplicate_tensor_preparation(module) == {}
    assert tuple(call.operands) == (a.results[0], b.results[0])


def test_broadcast_binary_inputs_merge_when_maps_match():
    x, s = builtin.TensorType(F32, [7, 3]), builtin.TensorType(F32, [3])
    module, _, block = function([x, s])
    maps = [AffineMap.identity(2), AffineMap.from_callable(lambda d0, d1: (d1,)), AffineMap.identity(2)]

    def scale(scalar):
        product = arith.MulfOp(scalar.args[0], scalar.args[1])
        return [product, ops.YieldOp(product)]

    a = generic(block, block.args, x, scale, "first", maps=maps)
    b = generic(block, block.args, x, scale, "second", maps=maps)
    call = observe(module, block, a.results[0], b.results[0])
    assert deduplicate_tensor_preparation(module, pure_elementwise=True) == {"linalg.generic": 1}
    assert tuple(call.operands) == (a.results[0], a.results[0])


def test_index_driven_tables_merge():
    # A positional table depends only on loop indices, the shape of a RoPE angle table.
    typ = builtin.TensorType(F32, [8, 16])
    module, _, block = function([typ])

    def angle(scalar):
        index = ops.IndexOp(1)
        integer = arith.IndexCastOp(index, builtin.i32)
        value = arith.SIToFPOp(integer, F32)
        sine = math.SinOp(value)
        return [index, integer, value, sine, ops.YieldOp(sine)]

    a = generic(block, [block.args[0]], typ, angle, "first")
    b = generic(block, [block.args[0]], typ, angle, "second")
    observe(module, block, a.results[0], b.results[0])
    assert deduplicate_tensor_preparation(module, pure_elementwise=True) == {"linalg.generic": 1}


def test_saturating_quantizers_of_one_activation_merge():
    x, q = builtin.TensorType(F32, [8, 32]), builtin.TensorType(builtin.i8, [8, 32])
    module, _, block = function([x])

    def quantize(scalar):
        scale = arith.ConstantOp(builtin.FloatAttr(32.0, F32))
        low = arith.ConstantOp(builtin.FloatAttr(-128.0, F32))
        high = arith.ConstantOp(builtin.FloatAttr(127.0, F32))
        scaled = arith.MulfOp(scalar.args[0], scale)
        rounded = math.RoundEvenOp(scaled)
        clamped = arith.MinimumfOp(arith.MaximumfOp(rounded, low), high)
        integer = arith.FPToSIOp(clamped, builtin.i8)
        return [scale, low, high, scaled, rounded, clamped.lhs.owner, clamped, integer, ops.YieldOp(integer)]

    quantizers = [generic(block, [block.args[0]], q, quantize, name) for name in ("q", "k", "v")]
    call = observe(module, block, *(op.results[0] for op in quantizers))
    assert deduplicate_tensor_preparation(module, pure_elementwise=True) == {"linalg.generic": 2}
    assert tuple(call.operands) == (quantizers[0].results[0],) * 3


def test_inexact_casts_merge_only_under_the_pure_elementwise_selection():
    x, y = builtin.TensorType(builtin.i32, [2, 3]), builtin.TensorType(F32, [2, 3])
    module, _, block = function([x])

    def cast(scalar):
        value = arith.SIToFPOp(scalar.args[0], F32)
        return [value, ops.YieldOp(value)]

    a = generic(block, [block.args[0]], y, cast, "first")
    b = generic(block, [block.args[0]], y, cast, "second")
    observe(module, block, a.results[0], b.results[0])
    assert deduplicate_tensor_preparation(module) == {}
    assert deduplicate_tensor_preparation(module, pure_elementwise=True) == {"linalg.generic": 1}


def test_duplicates_separated_by_an_opaque_call_still_merge():
    # Tensor SSA values are immutable; a call cannot change what either generic computes.
    typ = builtin.TensorType(F32, [7, 3])
    module, _, block = function([typ])
    module.body.block.add_op(func.FuncOp.external("effect", [], []))
    a = generic(block, [block.args[0]], typ, add_constant(0.5), "first")
    block.add_op(func.CallOp("effect", [], []))
    b = generic(block, [block.args[0]], typ, add_constant(0.5), "second")
    observe(module, block, a.results[0], b.results[0])
    assert deduplicate_tensor_preparation(module, pure_elementwise=True) == {"linalg.generic": 1}


def _reduction(block, typ):
    out = builtin.TensorType(F32, typ.get_shape()[:1])
    maps = [AffineMap.identity(2), AffineMap.from_callable(lambda d0, d1: (d0,))]

    def total(scalar):
        add = arith.AddfOp(scalar.args[0], scalar.args[1])
        return [add, ops.YieldOp(add)]

    return lambda label: generic(block, [block.args[0]], out, total, label, maps=maps,
                                 iterators=[IteratorTypeAttr.parallel(), IteratorTypeAttr.reduction()])


def _reads_destination(block, typ):
    def accumulate(scalar):
        add = arith.AddfOp(scalar.args[0], scalar.args[1])
        return [add, ops.YieldOp(add)]

    return lambda label: generic(block, [block.args[0]], typ, accumulate, label)


def _live_destination(block, typ):
    return lambda label: generic(block, [block.args[0]], typ, add_constant(0.5), label, destination=block.args[1])


def _non_pure_body(block, typ):
    integer = builtin.TensorType(builtin.i32, typ.get_shape())

    def divide(scalar):
        two = arith.ConstantOp(builtin.IntegerAttr(2, builtin.i32))
        quotient = arith.DivSIOp(arith.FPToSIOp(scalar.args[0], builtin.i32), two)
        return [two, quotient.lhs.owner, quotient, ops.YieldOp(quotient)]

    return lambda label: generic(block, [block.args[0]], integer, divide, label)


def _strict_scalar_operation(block, typ):
    def build(label):
        op = generic(block, [block.args[0]], typ, add_constant(0.5), label)
        next(inner for inner in op.body.block.ops if inner.name == "arith.addf").attributes["strictfp"] = (
            builtin.UnitAttr())
        return op
    return build


def _unknown_attribute(block, typ):
    def build(label):
        op = generic(block, [block.args[0]], typ, add_constant(0.5), label)
        op.attributes["library_call"] = builtin.StringAttr("opaque")
        return op
    return build


@pytest.mark.parametrize("case", [_reduction, _reads_destination, _live_destination, _non_pure_body,
                                  _strict_scalar_operation, _unknown_attribute])
def test_unproved_generics_are_never_merged(case):
    typ = builtin.TensorType(F32, [7, 3])
    module, _, block = function([typ, typ])
    build = case(block, typ)
    a, b = build("first"), build("second")
    call = observe(module, block, a.results[0], b.results[0])
    assert deduplicate_tensor_preparation(module, pure_elementwise=True) == {}
    assert tuple(call.operands) == (a.results[0], b.results[0])


def test_strictfp_function_is_skipped():
    typ = builtin.TensorType(F32, [7, 3])
    module, f, block = function([typ])
    f.attributes["strictfp"] = builtin.UnitAttr()
    a = generic(block, [block.args[0]], typ, add_constant(0.5), "first")
    b = generic(block, [block.args[0]], typ, add_constant(0.5), "second")
    observe(module, block, a.results[0], b.results[0])
    assert deduplicate_tensor_preparation(module, pure_elementwise=True) == {}


@pytest.mark.parametrize("difference", ["constant", "operand", "map"])
def test_distinct_computations_stay_separate(difference):
    typ = builtin.TensorType(F32, [3, 3])
    module, _, block = function([typ, typ])

    if difference == "map":
        transpose = [AffineMap.from_callable(lambda d0, d1: (d1, d0)), AffineMap.identity(2)]
        a = generic(block, [block.args[0]], typ, add_constant(0.5), "first")
        b = generic(block, [block.args[0]], typ, add_constant(0.5), "second", maps=transpose)
    else:
        a = generic(block, [block.args[0]], typ, add_constant(0.5), "first")
        b = generic(block, [block.args[1] if difference == "operand" else block.args[0]], typ,
                    add_constant(0.25 if difference == "constant" else 0.5), "second")
    call = observe(module, block, a.results[0], b.results[0])
    assert deduplicate_tensor_preparation(module, pure_elementwise=True) == {}
    assert tuple(call.operands) == (a.results[0], b.results[0])


def test_independently_returned_computations_keep_separate_storage():
    typ = builtin.TensorType(F32, [7, 3])
    block = Block(arg_types=[typ])
    f = func.FuncOp("forward", ([typ], [typ, typ]), Region(block))
    module = builtin.ModuleOp([f])
    a = generic(block, [block.args[0]], typ, add_constant(0.5), "first")
    b = generic(block, [block.args[0]], typ, add_constant(0.5), "second")
    block.add_op(func.ReturnOp(a.results[0], b.results[0]))
    assert deduplicate_tensor_preparation(module, pure_elementwise=True) == {}


@pytest.mark.parametrize("kind", ["dynamic", "encoding"])
def test_dynamic_shapes_and_encodings_refuse(kind):
    if kind == "dynamic":
        typ = builtin.TensorType(F32, [-1, 3])
        module, _, block = function([typ, builtin.IndexType()])
        size = (block.args[1],)
    else:
        typ = builtin.TensorType(F32, [7, 3], builtin.StringAttr("layout"))
        module, _, block = function([typ])
        size = ()
    built = []
    for label in ("first", "second"):
        empty = tensor.EmptyOp(size, typ)
        block.add_op(empty)
        built.append(generic(block, [block.args[0]], typ, add_constant(0.5), label, destination=empty.tensor))
    observe(module, block, *(op.results[0] for op in built))
    assert deduplicate_tensor_preparation(module, pure_elementwise=True) == {}


def test_text_entry_point_forwards_the_selection():
    source = """builtin.module {
  func.func @forward(%x: tensor<4xf32>) {
    %e0 = tensor.empty() : tensor<4xf32>
    %a = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>],
        iterator_types = ["parallel"]} ins(%x : tensor<4xf32>) outs(%e0 : tensor<4xf32>) {
    ^bb0(%in: f32, %out: f32):
      %t = math.exp %in : f32
      linalg.yield %t : f32
    } -> tensor<4xf32>
    %e1 = tensor.empty() : tensor<4xf32>
    %b = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>],
        iterator_types = ["parallel"]} ins(%x : tensor<4xf32>) outs(%e1 : tensor<4xf32>) {
    ^bb0(%in: f32, %out: f32):
      %t = math.exp %in : f32
      linalg.yield %t : f32
    } -> tensor<4xf32>
    func.call @observe(%a, %b) : (tensor<4xf32>, tensor<4xf32>) -> ()
    func.return
  }
  func.func private @observe(tensor<4xf32>, tensor<4xf32>)
}"""
    unchanged, report = rewrite_text(source)
    assert unchanged == source and report == {}
    output, report = rewrite_text(source, pure_elementwise=True)
    assert report == {"linalg.generic": 1}
    assert output.count("math.exp") == 1


def test_pure_elementwise_selection_implies_the_exact_preparation_selection():
    from merlin.llvmlower.impr_features import normalize
    from merlin.llvmlower.tensor_provenance_cse import FEATURE, PURE_ELEMENTWISE_FEATURE, ensure_registered

    ensure_registered()
    assert normalize({PURE_ELEMENTWISE_FEATURE}) == {FEATURE, PURE_ELEMENTWISE_FEATURE}
    assert normalize({FEATURE}) == {FEATURE}


def test_host_lowering_shares_computations_and_keeps_every_bit(tmp_path):
    import io

    import numpy as np
    from xdsl.printer import Printer

    from merlin.llvmlower.abi import HostModel
    from merlin.llvmlower.lower import lower_model
    from merlin.llvmlower.tensor_provenance_cse import PURE_ELEMENTWISE_FEATURE

    typ, row = builtin.TensorType(F32, [2, 3]), builtin.TensorType(F32, [2])
    block = Block(arg_types=[typ])
    f = func.FuncOp("forward", ([typ], [row, row]), Region(block))
    module = builtin.ModuleOp([f])

    def scale(scalar):
        factor = arith.ConstantOp(builtin.FloatAttr(0.37, F32))
        product = arith.MulfOp(scalar.args[0], factor)
        return [factor, product, ops.YieldOp(product)]

    def extreme(value, combine, seed):
        # Max/min reductions are exact in any order; they keep the duplicates out of the return cone.
        start = arith.ConstantOp(builtin.FloatAttr(seed, F32))
        empty = tensor.EmptyOp((), row)
        fill = ops.FillOp((start.result,), (empty.tensor,), (row,))
        block.add_ops([start, empty, fill])

        def body(scalar):
            combined = combine(scalar.args[0], scalar.args[1])
            return [combined, ops.YieldOp(combined)]

        return generic(block, [value], row, body, "extreme", destination=fill.results[0],
                       maps=[AffineMap.identity(2), AffineMap.from_callable(lambda d0, d1: (d0,))],
                       iterators=[IteratorTypeAttr.parallel(), IteratorTypeAttr.reduction()])

    a = generic(block, [block.args[0]], typ, scale, "first")
    b = generic(block, [block.args[0]], typ, scale, "second")
    high = extreme(a.results[0], arith.MaximumfOp, float("-inf"))
    low = extreme(b.results[0], arith.MinimumfOp, float("inf"))
    block.add_op(func.ReturnOp(high.results[0], low.results[0]))
    stream = io.StringIO()
    Printer(stream=stream, print_generic_format=True).print_op(module)

    result = lower_model(stream.getvalue(), tmp_path / "shared", features=frozenset({PURE_ELEMENTWISE_FEATURE}))
    report = result.stats["tensor_preparation_cse"]
    assert report["rewrites"] == {"linalg.generic": 1} and report["pure_elementwise"] is True

    model = HostModel.load(str(result.host_so))
    values = np.array([[-3.5, -1e-7, 0.0], [1.25, 1e30, 7.0]], dtype=np.float32)
    original = values.copy()
    buffers = [np.full(20, 73, np.float32) for _ in range(2)]
    outputs = [storage[8:10] for storage in buffers]
    model([(v.ctypes.data, v.shape) for v in (values, *outputs)])
    product = values * np.float32(0.37)
    for output, storage, expected in zip(outputs, buffers, (product.max(axis=1), product.min(axis=1)), strict=True):
        np.testing.assert_array_equal(output.view(np.uint32), expected.view(np.uint32))
        np.testing.assert_array_equal(storage[:8], np.full(8, 73, np.float32))
        np.testing.assert_array_equal(storage[10:], np.full(10, 73, np.float32))
    np.testing.assert_array_equal(values, original)
