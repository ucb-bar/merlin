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


def test_shared_producers_of_returned_values_merge_but_returns_stay_distinct():
    # Merging the producers makes both returned computations identical; they still return two values.
    typ = builtin.TensorType(F32, [7, 3])
    block = Block(arg_types=[typ])
    f = func.FuncOp("forward", ([typ], [typ, typ]), Region(block))
    module = builtin.ModuleOp([f])
    a = generic(block, [block.args[0]], typ, add_constant(0.5), "first")
    b = generic(block, [block.args[0]], typ, add_constant(0.5), "second")
    ca = generic(block, [a.results[0]], typ, add_constant(1.0), "first-out")
    cb = generic(block, [b.results[0]], typ, add_constant(1.0), "second-out")
    ret = func.ReturnOp(ca.results[0], cb.results[0])
    block.add_op(ret)
    assert deduplicate_tensor_preparation(module, pure_elementwise=True) == {"linalg.generic": 1}
    assert ca.operands[0] is cb.operands[0] is a.results[0]
    assert tuple(ret.operands) == (ca.results[0], cb.results[0])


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


def _shared_extremes_source():
    """Two identical scalings of one input, each read by a reduction that keeps it out of the return cone."""
    import io

    from xdsl.printer import Printer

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

    return stream.getvalue()


@pytest.fixture
def default_selection(monkeypatch):
    monkeypatch.delenv("MERLIN_PASSES", raising=False)
    monkeypatch.delenv("MERLIN_PURE_TENSOR_CSE", raising=False)


def test_host_lowering_shares_computations_and_keeps_every_bit(tmp_path, default_selection):
    import numpy as np

    from merlin.llvmlower.abi import HostModel
    from merlin.llvmlower.lower import lower_model
    from merlin.llvmlower.tensor_provenance_cse import PURE_ELEMENTWISE_FEATURE

    result = lower_model(_shared_extremes_source(), tmp_path / "shared", features=frozenset({PURE_ELEMENTWISE_FEATURE}))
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


def test_default_host_lowering_shares_without_a_selection(tmp_path, default_selection):
    from merlin.llvmlower.lower import lower_model

    report = lower_model(_shared_extremes_source(), tmp_path / "default").stats["tensor_preparation_cse"]
    assert report["rewrites"] == {"linalg.generic": 1} and report["selection"] == "default"


@pytest.mark.parametrize("variable, value", [("MERLIN_PASSES", "-pure-tensor-cse"), ("MERLIN_PURE_TENSOR_CSE", "0")])
def test_opted_out_host_lowering_keeps_its_source(tmp_path, default_selection, monkeypatch, variable, value):
    from merlin.llvmlower.lower import lower_model

    monkeypatch.setenv(variable, value)
    stats = lower_model(_shared_extremes_source(), tmp_path / "opted-out").stats
    assert "tensor_preparation_cse" not in stats


def test_vector_host_lowering_keeps_its_source_by_default(tmp_path, default_selection):
    from merlin.llvmlower.lower import lower_model

    stats = lower_model(_shared_extremes_source(), tmp_path / "vector", vectorize=True).stats
    assert "tensor_preparation_cse" not in stats
    assert stats["pure_tensor_cse_default_skipped"] == "non_serial_host_route"


def _seed(block, value, out_type):
    start = arith.ConstantOp(builtin.FloatAttr(value, F32))
    empty = tensor.EmptyOp((), out_type)
    fill = ops.FillOp((start.result,), (empty.tensor,), (out_type,))
    block.add_ops([start, empty, fill])
    return fill


def _row_absmax(block, value, seed, label, *, over=1):
    row = seed.results[0].type
    keep = (lambda d0, d1: (d0,)) if over == 1 else (lambda d0, d1: (d1,))
    iterators = [IteratorTypeAttr.parallel(), IteratorTypeAttr.reduction()]

    def body(scalar):
        magnitude = math.AbsFOp(scalar.args[0])
        largest = arith.MaximumfOp(magnitude, scalar.args[1])
        return [magnitude, largest, ops.YieldOp(largest)]

    return generic(block, [value], row, body, label, destination=seed.results[0],
                   maps=[AffineMap.identity(2), AffineMap.from_callable(keep)],
                   iterators=iterators if over == 1 else iterators[::-1])


def test_identical_seeded_reductions_merge_with_their_fills():
    typ, row = builtin.TensorType(F32, [8, 32]), builtin.TensorType(F32, [8])
    module, _, block = function([typ])
    a = _row_absmax(block, block.args[0], _seed(block, 0.0, row), "first")
    b = _row_absmax(block, block.args[0], _seed(block, 0.0, row), "second")
    call = observe(module, block, a.results[0], b.results[0])
    # Equal fill seeds let the reductions match; the fills themselves are destinations, so they stay.
    assert deduplicate_tensor_preparation(module, pure_elementwise=True) == {
        "arith.constant": 1, "linalg.generic": 1}
    assert tuple(call.operands) == (a.results[0], a.results[0])


def test_default_selection_keeps_reductions_separate():
    typ, row = builtin.TensorType(F32, [8, 32]), builtin.TensorType(F32, [8])
    module, _, block = function([typ])
    a = _row_absmax(block, block.args[0], _seed(block, 0.0, row), "first")
    b = _row_absmax(block, block.args[0], _seed(block, 0.0, row), "second")
    observe(module, block, a.results[0], b.results[0])
    assert deduplicate_tensor_preparation(module) == {"arith.constant": 1}


def test_a_dynamic_quantization_chain_collapses_to_one():
    # Per-row scale from a seeded |x| maximum, then the saturating quantizer that reads it.
    x, row, q = builtin.TensorType(F32, [8, 32]), builtin.TensorType(F32, [8]), builtin.TensorType(builtin.i8, [8, 32])
    module, _, block = function([x])

    def chain(label):
        largest = _row_absmax(block, block.args[0], _seed(block, 0.0, row), label)

        def inverse(scalar):
            limit = arith.ConstantOp(builtin.FloatAttr(127.0, F32))
            ratio = arith.DivfOp(limit, scalar.args[0])
            return [limit, ratio, ops.YieldOp(ratio)]

        scale = generic(block, [largest.results[0]], row, inverse, label)

        def quantize(scalar):
            scaled = arith.MulfOp(scalar.args[0], scalar.args[1])
            rounded = math.RoundEvenOp(scaled)
            integer = arith.FPToSIOp(rounded, builtin.i8)
            return [scaled, rounded, integer, ops.YieldOp(integer)]

        maps = [AffineMap.identity(2), AffineMap.from_callable(lambda d0, d1: (d0,)), AffineMap.identity(2)]
        return generic(block, [block.args[0], scale.results[0]], q, quantize, label, maps=maps)

    first, second = chain("first"), chain("second")
    call = observe(module, block, first.results[0], second.results[0])
    assert deduplicate_tensor_preparation(module, pure_elementwise=True)["linalg.generic"] == 3
    assert tuple(call.operands) == (first.results[0], first.results[0])


@pytest.mark.parametrize("difference", ["seed_value", "seed_root", "input", "reduced_dimension"])
def test_distinct_reductions_stay_separate(difference):
    typ = builtin.TensorType(F32, [8, 8])
    row = builtin.TensorType(F32, [8])
    module, _, block = function([typ, typ, row])
    first_seed = SimpleSeed(block.args[2]) if difference == "seed_root" else _seed(block, 0.0, row)
    a = _row_absmax(block, block.args[0], first_seed, "first")
    if difference == "seed_root":
        b = _row_absmax(block, block.args[0], _seed(block, 0.0, row), "second")
    else:
        b = _row_absmax(block, block.args[1] if difference == "input" else block.args[0],
                        _seed(block, 1.0 if difference == "seed_value" else 0.0, row), "second",
                        over=0 if difference == "reduced_dimension" else 1)
    call = observe(module, block, a.results[0], b.results[0])
    report = deduplicate_tensor_preparation(module, pure_elementwise=True)
    assert "linalg.generic" not in report
    assert tuple(call.operands) == (a.results[0], b.results[0])


class SimpleSeed:
    """A seed that is already a value, such as a caller-provided accumulator."""

    def __init__(self, value):
        self.results = (value,)


def _accumulate(block, lhs, rhs, init, label):
    maps = [AffineMap.from_callable(lambda d0, d1, d2: (d0, d2)), AffineMap.from_callable(lambda d0, d1, d2: (d2, d1)),
            AffineMap.from_callable(lambda d0, d1, d2: (d0, d1))]

    def body(scalar):
        product = arith.MulfOp(scalar.args[0], scalar.args[1])
        total = arith.AddfOp(scalar.args[2], product)
        return [product, total, ops.YieldOp(total)]

    return generic(block, [lhs, rhs], init.results[0].type, body, label, destination=init.results[0], maps=maps,
                   iterators=[IteratorTypeAttr.parallel(), IteratorTypeAttr.parallel(), IteratorTypeAttr.reduction()])


@pytest.mark.parametrize("seed", ["fill", "broadcast"])
def test_seeds_of_distinct_writers_are_not_shared(seed):
    # One shared seed for two different writers would force bufferization to copy it for one of them.
    x, w, out = builtin.TensorType(F32, [8, 4]), builtin.TensorType(F32, [4, 6]), builtin.TensorType(F32, [8, 6])
    bias = builtin.TensorType(F32, [6])
    module, _, block = function([x, w, w, bias])

    def init(label):
        if seed == "fill":
            return _seed(block, 0.0, out)

        def copy(scalar):
            return [ops.YieldOp(scalar.args[0])]

        return generic(block, [block.args[3]], out, copy, label,
                       maps=[AffineMap.from_callable(lambda d0, d1: (d1,)), AffineMap.identity(2)])

    first = _accumulate(block, block.args[0], block.args[1], init("first-init"), "first")
    second = _accumulate(block, block.args[0], block.args[2], init("second-init"), "second")
    observe(module, block, first.results[0], second.results[0])
    report = deduplicate_tensor_preparation(module, pure_elementwise=True)
    assert "linalg.generic" not in report and "linalg.fill" not in report
    assert first.operands[-1] is not second.operands[-1]


def test_a_fill_into_a_live_destination_is_not_merged():
    row = builtin.TensorType(F32, [8])
    module, _, block = function([row])
    start = arith.ConstantOp(builtin.FloatAttr(0.0, F32))
    block.add_op(start)
    fills = [ops.FillOp((start.result,), (block.args[0],), (row,)) for _ in range(2)]
    block.add_ops(fills)
    observe(module, block, *(f.results[0] for f in fills))
    assert "linalg.fill" not in deduplicate_tensor_preparation(module, pure_elementwise=True)


def _splat(block, value, typ):
    start = arith.ConstantOp(builtin.FloatAttr(value, F32))
    splat = tensor.SplatOp(start.result, (), typ)
    block.add_ops([start, splat])
    return splat


def _named_reduction(block, value, seed, label, *, combine=arith.MaximumfOp, dimension=1):
    from xdsl.dialects.linalg.ops import ReduceOp

    body = Block(arg_types=[F32, F32])
    combined = combine(body.args[0], body.args[1])
    body.add_ops([combined, ops.YieldOp(combined)])
    op = ReduceOp(value, seed.results[0], builtin.DenseArrayBase.from_list(builtin.i64, [dimension]), Region(body))
    op.attributes["prov.source_node_ids"] = builtin.ArrayAttr([builtin.StringAttr(label)])
    block.add_op(op)
    return op


def test_seeds_of_distinct_named_reductions_are_not_shared():
    typ, row = builtin.TensorType(F32, [8, 32]), builtin.TensorType(F32, [8])
    module, _, block = function([typ, typ])
    first = _named_reduction(block, block.args[0], _splat(block, float("-inf"), row), "first")
    second = _named_reduction(block, block.args[1], _splat(block, float("-inf"), row), "second")
    observe(module, block, first.results[0], second.results[0])
    report = deduplicate_tensor_preparation(module, pure_elementwise=True)
    assert "tensor.splat" not in report
    assert first.operands[-1] is not second.operands[-1]


def test_repeated_activation_ranges_merge_to_one_minimum_and_one_maximum():
    # The captured activation-range pattern: per-row max and min of one tensor, once per consumer.
    typ, row = builtin.TensorType(F32, [8, 32]), builtin.TensorType(F32, [8])
    module, _, block = function([typ])
    ranges = []
    for label in ("q", "k", "v"):
        high = _named_reduction(block, block.args[0], _splat(block, float("-inf"), row), label + "-max")
        low = _named_reduction(block, block.args[0], _splat(block, float("inf"), row), label + "-min",
                               combine=arith.MinimumfOp)
        ranges += [high, low]
    call = observe(module, block, *(op.results[0] for op in ranges))
    assert deduplicate_tensor_preparation(module, pure_elementwise=True) == {
        "arith.constant": 4, "linalg.reduce": 4}
    assert tuple(call.operands) == (ranges[0].results[0], ranges[1].results[0]) * 3


def test_default_selection_keeps_named_reductions_separate():
    typ, row = builtin.TensorType(F32, [8, 32]), builtin.TensorType(F32, [8])
    module, _, block = function([typ])
    a = _named_reduction(block, block.args[0], _splat(block, float("-inf"), row), "first")
    b = _named_reduction(block, block.args[0], _splat(block, float("-inf"), row), "second")
    observe(module, block, a.results[0], b.results[0])
    assert "linalg.reduce" not in deduplicate_tensor_preparation(module)


def test_generic_reductions_seeded_by_identical_splats_merge():
    typ, row = builtin.TensorType(F32, [8, 32]), builtin.TensorType(F32, [8])
    module, _, block = function([typ])
    a = _row_absmax(block, block.args[0], _splat(block, 0.0, row), "first")
    b = _row_absmax(block, block.args[0], _splat(block, 0.0, row), "second")
    call = observe(module, block, a.results[0], b.results[0])
    assert deduplicate_tensor_preparation(module, pure_elementwise=True)["linalg.generic"] == 1
    assert tuple(call.operands) == (a.results[0], a.results[0])


@pytest.mark.parametrize("difference", ["dimension", "seed_value", "seed_root", "input", "strict", "attribute"])
def test_distinct_named_reductions_stay_separate(difference):
    typ, row = builtin.TensorType(F32, [8, 8]), builtin.TensorType(F32, [8])
    module, _, block = function([typ, typ, row])
    a = _named_reduction(block, block.args[0], SimpleSeed(block.args[2]) if difference == "seed_root"
                         else _splat(block, float("-inf"), row), "first")
    b = _named_reduction(block, block.args[1] if difference == "input" else block.args[0],
                         _splat(block, 0.0 if difference == "seed_value" else float("-inf"), row), "second",
                         dimension=0 if difference == "dimension" else 1)
    if difference == "strict":
        for op in (a, b):
            op.regions[0].block.first_op.attributes["strictfp"] = builtin.UnitAttr()
    if difference == "attribute":
        b.attributes["unknown.mode"] = builtin.StringAttr("different")
    call = observe(module, block, a.results[0], b.results[0])
    assert "linalg.reduce" not in deduplicate_tensor_preparation(module, pure_elementwise=True)
    assert tuple(call.operands) == (a.results[0], b.results[0])


def test_host_lowering_shares_named_reductions_and_keeps_every_bit(tmp_path, default_selection):
    import io

    import numpy as np
    from xdsl.printer import Printer

    from merlin.llvmlower.abi import HostModel
    from merlin.llvmlower.lower import lower_model

    typ, row = builtin.TensorType(F32, [4, 6]), builtin.TensorType(F32, [4])
    block = Block(arg_types=[typ])
    f = func.FuncOp("forward", ([typ], [row, row]), Region(block))
    module = builtin.ModuleOp([f])
    first = _named_reduction(block, block.args[0], _splat(block, float("-inf"), row), "first")
    second = _named_reduction(block, block.args[0], _splat(block, float("-inf"), row), "second")

    def times(factor):
        def body(scalar):
            constant = arith.ConstantOp(builtin.FloatAttr(factor, F32))
            product = arith.MulfOp(scalar.args[0], constant)
            return [constant, product, ops.YieldOp(product)]
        return body

    doubled = generic(block, [first.results[0]], row, times(2.0), "doubled")
    tripled = generic(block, [second.results[0]], row, times(3.0), "tripled")
    block.add_op(func.ReturnOp(doubled.results[0], tripled.results[0]))
    stream = io.StringIO()
    Printer(stream=stream, print_generic_format=True).print_op(module)

    result = lower_model(stream.getvalue(), tmp_path / "named")
    assert result.stats["tensor_preparation_cse"]["rewrites"]["linalg.reduce"] == 1
    model = HostModel.load(str(result.host_so))
    values = np.array([[-3.5, -1e-7, 0.0, 9.0, -0.0, 2.5], [1.25, 1e30, 7.0, -8.0, 3.0, 3.0],
                       [-1.0, -2.0, -3.0, -4.0, -5.0, -6.0], [0.5, 0.25, 0.125, 4.0, 2.0, 1.0]], dtype=np.float32)
    outputs = [np.full(4, 73, np.float32) for _ in range(2)]
    model([(v.ctypes.data, v.shape) for v in (values, *outputs)])
    largest = values.max(axis=1)
    for output, factor in zip(outputs, (2.0, 3.0), strict=True):
        expected = largest * np.float32(factor)
        np.testing.assert_array_equal(output.view(np.uint32), expected.view(np.uint32))


_UNIQUE = """builtin.module {
  func.func @forward(%x: tensor<4xf32>) -> tensor<4xf32> {
    %e = tensor.empty() : tensor<4xf32>
    %y = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>],
        iterator_types = ["parallel"]} ins(%x : tensor<4xf32>) outs(%e : tensor<4xf32>) {
    ^bb0(%in: f32, %out: f32):
      %t = math.exp %in : f32
      linalg.yield %t : f32
    } -> tensor<4xf32>
    func.return %y : tensor<4xf32>
  }
}"""

# Valid upstream MLIR whose custom tensor.insert_slice form the pinned xDSL parser cannot read.
_UNREADABLE = """module {
  func.func @forward(%a: tensor<4x8xf32>) -> tensor<4x16xf32> {
    %z = arith.constant 0.0 : f32
    %e = tensor.splat %z : tensor<4x16xf32>
    %0 = tensor.insert_slice %a into %e[0, 0] [4, 8] [1, 1] : tensor<4x8xf32> into tensor<4x16xf32>
    return %0 : tensor<4x16xf32>
  }
}"""


def test_default_lowering_without_duplicates_leaves_no_trace(tmp_path, default_selection):
    from merlin.llvmlower.lower import lower_model

    stats = lower_model(_UNIQUE, tmp_path / "unique").stats
    assert "tensor_preparation_cse" not in stats and "pure_tensor_cse_default_skipped" not in stats
    assert not (tmp_path / "unique" / "tensor-preparation-cse.json").exists()


def test_default_lowering_keeps_a_source_the_parser_cannot_read(tmp_path, default_selection):
    from merlin.llvmlower.lower import lower_model

    # The textual route reads upstream MLIR without the xDSL parser.
    stats = lower_model(_UNREADABLE, tmp_path / "unreadable", textual=True).stats
    assert "tensor_preparation_cse" not in stats
    assert stats["pure_tensor_cse_default_skipped"] == "unparsed_source"
