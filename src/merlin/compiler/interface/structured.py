"""Standard MLIR bodies for verified window and scaled projection dispatches."""

from __future__ import annotations

from dataclasses import dataclass
from math import prod

from xdsl.dialects import arith, math, tensor
from xdsl.dialects.builtin import (
    AffineMapAttr, ArrayAttr, DenseArrayBase, DenseIntOrFPElementsAttr, DictionaryAttr, FloatAttr, IntegerAttr, StringAttr, TensorType,
    f32, i8, i32, i64,
)
from xdsl.dialects.linalg.attrs import IteratorTypeAttr
from xdsl.dialects.linalg.ops import GenericOp, MatmulOp, TransposeOp, YieldOp
from xdsl.ir import Block, Region
from xdsl.ir.affine import AffineExpr, AffineMap

from merlin.compiler.discovery.contraction import _CutRefused, _accumulator_consumer, _scaled_exit, float_factors, rounded_product
from merlin.compiler.frontend import ir
from merlin.compiler.interface.moves import cast_loop, casts, swaps
from merlin.compiler.interface.tiles import product_formats
from merlin.compiler.interface.window import attributes, decode_geometry
from merlin.contracts.numerics.readout import GroupedScale, scale_values


@dataclass(frozen=True)
class Product:
    operands: tuple[int, int]
    scale: float | GroupedScale | None
    relu: bool
    bias: int | None = None


@dataclass(frozen=True)
class FloatProduct(Product):
    """A product of short floats, with its sums rounded to the format of the result. The device rounds where its design says.

    With ``transposed``, the dispatch holds the second factor by its other axis, as the mapping loads it."""

    transposed: bool = False


@dataclass(frozen=True)
class WindowReadout:
    """What a window applies between its accumulator and its result. No scale is a raw result."""

    scale: float | GroupedScale | None = None
    relu: bool = False


def _zero(block, shape, element):
    zero = arith.ConstantOp.from_int_and_width(0, element)
    splat = tensor.SplatOp(zero.result, [], TensorType(element, shape))
    block.add_ops([zero, splat])
    return splat.result


def signed_dot(block, lhs, rhs):
    """Build a rank-two or batched signed dot."""
    shape = lhs.type.get_shape()
    d = AffineExpr.dimension
    m, n, k = (d(i) for i in range(len(shape) - 2, len(shape) + 1))
    batch = (d(0),) if len(shape) == 3 else ()
    init = _zero(block, (*shape[:-1], rhs.type.get_shape()[-1]), i32)
    return _signed_reduction(block, lhs, rhs, init, [(*batch, m, k), (*batch, k, n), (*batch, m, n)],
                             parallel=len(shape), reduction=1)


def float_dot(block, lhs, rhs, element, *, transposed):
    """Build a rank-two or batched product of short floats. Its FP32 sums are rounded once, to ``element``."""
    shape = lhs.type.get_shape()
    if transposed:
        *batch, columns, depth = rhs.type.get_shape()
        empty = tensor.EmptyOp([], TensorType(rhs.type.element_type, (*batch, depth, columns)))
        order = DenseArrayBase.from_list(i64, [*range(len(batch)), len(batch) + 1, len(batch)])
        block.add_ops([empty, turned := TransposeOp(rhs, empty.tensor, order, empty.tensor.type)])
        rhs = turned.results[0]
    wide = []
    for value in (lhs, rhs):
        block.add_ops(ops := cast_loop(value, arith.ExtFOp, f32))
        wide.append(ops[-1].results[0])
    zero = arith.ConstantOp(FloatAttr(0.0, f32))
    init = tensor.SplatOp(zero.result, [], TensorType(f32, (*shape[:-1], rhs.type.get_shape()[-1])))
    if len(shape) == 2:
        dot = MatmulOp(wide, [init.result], [init.result.type])
    else:
        body, d = Block(arg_types=[f32] * 3), AffineExpr.dimension
        product = arith.MulfOp(*body.args[:2])
        added = arith.AddfOp(product, body.args[2])
        body.add_ops([product, added, YieldOp(added.result)])
        maps = [AffineMapAttr(AffineMap(4, 0, tuple(map(d, axes)))) for axes in ((0, 1, 3), (0, 3, 2), (0, 1, 2))]
        dot = GenericOp(wide, [init.result], Region(body), maps,
                        [IteratorTypeAttr.parallel()] * 3 + [IteratorTypeAttr.reduction()], [init.result.type])
    rounded = cast_loop(dot.results[0], arith.TruncFOp, element)
    block.add_ops([zero, init, dot, *rounded])
    return rounded[-1].results[0]


def _signed_reduction(block, lhs, rhs, init, maps, *, parallel, reduction):
    body = Block(arg_types=[i8, i8, i32])
    lhs_i32, rhs_i32 = (arith.ExtSIOp(arg, i32) for arg in body.args[:2])
    product = arith.MuliOp(lhs_i32, rhs_i32)
    added = arith.AddiOp(product, body.args[2])
    body.add_ops([lhs_i32, rhs_i32, product, added, YieldOp(added.result)])
    compute = GenericOp(
        [lhs, rhs], [init], Region(body),
        [AffineMapAttr(AffineMap(parallel + reduction, 0, tuple(indices))) for indices in maps],
        [IteratorTypeAttr.parallel()] * parallel + [IteratorTypeAttr.reduction()] * reduction,
        [init.type],
    )
    block.add_op(compute)
    return compute.results[0]


def _collapse(block, value, groups):
    shape = value.type.get_shape()
    op = tensor.CollapseShapeOp.create(
        operands=[value],
        result_types=[TensorType(value.type.element_type, [prod(shape[i] for i in group) for group in groups])],
        properties={"reassociation": ArrayAttr(ArrayAttr(IntegerAttr(i, i64) for i in group) for group in groups)},
    )
    block.add_op(op)
    return op.result


def _window(block, conv, *, rectified=False, scale=None):
    """Build a signed window reduction over the source tensors, with spatial padding."""
    image, weight, *bias = block.args
    batch, height, width, channels = conv.window.input_shape
    kh, kw = conv.window.kernel
    oh, ow = conv.window.output_spatial
    sh, sw = conv.window.stride
    dh, dw = conv.window.dilation
    top, left, bottom, right = conv.window.padding

    def physical(values, axes):
        return values if axes is None else tuple(values[axes.index(i)] for i in range(len(axes)))

    if any(conv.window.padding):
        shape = physical((batch, height + top + bottom, width + left + right, channels), conv.image_permutation)
        offsets = physical((0, top, left, 0), conv.image_permutation)
        pad = tensor.InsertSliceOp.from_static_parameters(
            image, _zero(block, shape, i8), offsets, image.type.get_shape()
        )
        block.add_op(pad)
        image = pad.result
    n, y, x, f, ky, kx, c = (AffineExpr.dimension(i) for i in range(7))
    if len(weight.type.get_shape()) == 2:
        group_shapes = physical(((kh, kw, channels), (conv.filters,)), conv.weight_permutation)
        group_maps = physical(((ky, kx, c), (f,)), conv.weight_permutation)
        shape = TensorType(i8, [extent for group in group_shapes for extent in group])
        offset = 0
        reassociation = []
        for group in group_shapes:
            reassociation.append(ArrayAttr(IntegerAttr(i, i64) for i in range(offset, offset + len(group))))
            offset += len(group)
        expanded = tensor.ExpandShapeOp(weight, [], ArrayAttr(reassociation), shape.get_shape(), shape)
        block.add_op(expanded)
        weight = expanded.result
        weight_map = tuple(index for group in group_maps for index in group)
    else:
        weight_map = physical((ky, kx, c, f), conv.weight_permutation)

    output_dims = (f, n, y, x) if conv.transpose_output else (n, y, x, f)
    output_shape = (conv.filters, batch, oh, ow) if conv.transpose_output else (batch, oh, ow, conv.filters)
    init = _zero(block, output_shape, i32)
    maps = [
        physical((n, y * sh + ky * dh, x * sw + kx * dw, c), conv.image_permutation),
        weight_map,
        output_dims,
    ]
    compute = _signed_reduction(block, image, weight, init, maps, parallel=4, reduction=3)
    groups = ((0,), (1, 2, 3)) if conv.transpose_output else ((0, 1, 2), (3,))
    result = _collapse(block, compute, groups)
    if bias:
        result = bias_add(block, result, bias[0])
    if scale is None:
        return result
    return scaled_readout(block, relu(block, result) if rectified else result, scale)


def bias_add(block, result, bias):
    def compute(body):
        acc, shift, _ = body.args
        summed = arith.AddiOp(acc, shift)
        body.add_ops([summed, YieldOp(summed.result)])

    rank = len(result.type.get_shape())
    channel = AffineMap(rank, 0, (AffineExpr.dimension(rank - 1),))
    return _tensor_map(block, [result, bias], i32, compute, input_maps=[AffineMap.identity(rank), channel])


def relu(block, result):
    def compute(body):
        acc, _ = body.args
        zero = arith.ConstantOp.from_int_and_width(0, i32)
        maximum = arith.MaxSIOp(acc, zero)
        body.add_ops([zero, maximum, YieldOp(maximum.result)])

    return _tensor_map(block, [result], i32, compute)


def canonicalize_projection_exits(block):
    """Use the same proved signed-byte exit for dense, batched and spatial products.

    Re-match the cloned SSA chain before replacing it. An observable intermediate,
    a different clamp or an unproved cast must keep its original semantics.
    """
    for dot in tuple(block.ops):
        if not ir.integer_contraction(dot):
            continue
        start = _accumulator_consumer(dot, block, bias=True) or dot
        start = _accumulator_consumer(start, block, bias=False) or start
        try:
            chain, scale, proof = _scaled_exit(start, 8)
        except _CutRefused:
            continue
        if proof["identity"] != "binary32_rne_fixes_signed_byte_interval":
            continue
        old = chain[-1].results[0]
        # Only replace a terminal result. Keep the original provenance on its new owner.
        if not old.uses or any(use.operation is not block.last_op for use in old.uses):
            continue
        terminator = block.detach_op(block.last_op)
        new = scaled_readout(block, start.results[0], scale)
        new.owner.attributes.update(old.owner.attributes)
        block.add_op(terminator)
        old.replace_all_uses_with(new)
        for op in reversed(chain):
            block.erase_op(op)


def scaled_readout(block, result, scale):
    """Canonical binary32 multiply, round-to-nearest-even and signed-byte saturation."""
    inputs, maps = [result], None
    if isinstance(scale, GroupedScale):
        shape = result.type.get_shape()
        literal = arith.ConstantOp(DenseIntOrFPElementsAttr.from_list(
            TensorType(f32, (shape[-1],)), [scale.at(column) for column in range(shape[-1])]))
        block.add_op(literal)
        inputs.append(literal.result)
        maps = [AffineMap.identity(len(shape)), AffineMap(len(shape), 0, (AffineExpr.dimension(len(shape) - 1),))]

    def compute(body):
        acc, *columns, _ = body.args
        lower, upper = (arith.ConstantOp(FloatAttr(value, f32)) for value in (-128.0, 127.0))
        if columns:
            gain, constants = columns[0], []
        else:
            constant = arith.ConstantOp(FloatAttr(scale, f32))
            gain, constants = constant.result, [constant]
        converted = arith.SIToFPOp(acc, f32)
        scaled = arith.MulfOp(converted, gain)
        rounded = math.RoundEvenOp(scaled.result)
        bounded_below = arith.MaximumfOp(rounded.result, lower)
        bounded = arith.MinimumfOp(bounded_below, upper)
        byte = arith.FPToSIOp(bounded, i8)
        body.add_ops([*constants, lower, upper, converted, scaled, rounded, bounded_below, bounded, byte,
                      YieldOp(byte.result)])

    return _tensor_map(block, inputs, i8, compute, input_maps=maps)


def _tensor_map(block, inputs, element, scalar_body, *, input_maps=None):
    shape = inputs[0].type.get_shape()
    rank = len(shape)
    identity = AffineMap.identity(rank)
    output = tensor.EmptyOp([], TensorType(element, shape))
    body = Block(arg_types=[*(value.type.element_type for value in inputs), element])
    scalar_body(body)
    compute = GenericOp(
        inputs, [output.tensor], Region(body),
        [AffineMapAttr(indexing) for indexing in (*(input_maps or [identity]), identity)],
        [IteratorTypeAttr.parallel()] * rank, [output.tensor.type],
    )
    block.add_ops([output, compute])
    return compute.results[0]


def window_body(block, conv, end, *, rectified=False, scale=None):
    result = _window(block, conv, rectified=rectified, scale=scale)
    block.add_op(end([result]))
    return DictionaryAttr(attributes(conv))


def window(dispatch, *, block=None, attributes=None):
    """Validate that the window contract agrees with the structured computation."""
    attrs = dispatch.attributes if attributes is None else attributes
    geometry = attrs.get("window")
    if not isinstance(geometry, DictionaryAttr) or len(dispatch.operands) not in (2, 3) or len(dispatch.results) != 1:
        raise ValueError("structured convolution requires window metadata, image, weights and one result")
    result_type = dispatch.results[0].type
    if not isinstance(result_type, TensorType) or result_type.element_type not in (i8, i32):
        raise ValueError("a window returns signed bytes or 32-bit sums")
    if len(dispatch.operands) == 3 or result_type.element_type == i8:
        if geometry.data.get("output_layout") != StringAttr("positions_filters"):
            raise ValueError("a biased or narrowed window returns positions by filters")
        result_type = TensorType(i32, result_type.get_shape())
    conv = decode_geometry(geometry.data, dispatch.operands, result_type)
    block = dispatch.regions[0].block if block is None else block
    expected = Block(arg_types=block.arg_types)
    readout = window_readout(block)
    value = _window(expected, conv, rectified=readout.relu, scale=readout.scale)
    terminator = block.last_op.clone({block.last_op.operands[0]: value})
    expected.add_op(terminator)
    if not ir.same_typed_graph(expected, block):
        raise ValueError("structured window body disagrees with its geometry, operand layout or yield")
    return conv


def window_readout(block):
    """Read the rectifier and scale a window body applies to its sums, after any bias."""
    root = next((op for op in block.ops if op.name == "tensor.collapse_shape"
                 and str(op.results[0].type.element_type) == "i32"), None)
    if root is None:
        return WindowReadout()
    sums = _accumulator_consumer(root, block, bias=True) or root
    if sums.results[0] in block.last_op.operands:
        return WindowReadout()
    rectifier = _accumulator_consumer(sums, block, bias=False)
    try:
        _, scale, _ = _scaled_exit(rectifier if rectifier is not None else sums, 8)
    except _CutRefused as exc:
        raise ValueError("a narrowed window requires an exact scaled readout") from exc
    if rectifier is not None and min(scale_values(scale)) < 0:
        raise ValueError("negative scaling cannot commute with the device ReLU")
    return WindowReadout(scale, rectifier is not None)


def projections(dispatch, *, block=None, attributes=None, scaled_only=True):
    """Recover the operand roles and exact device readout from the standard SSA body."""
    from merlin.compiler.interface import _check_matmul_signature

    block = dispatch.regions[0].block if block is None else block
    attrs = dispatch.attributes if attributes is None else attributes
    by_output = {}
    outputs = tuple(block.last_op.operands)
    for root in block.ops:
        if ir.float_product(root):
            by_output[rounded_product(root)[-1].results[0]] = _float_product(root, block)
            continue
        if not ir.integer_contraction(root):
            continue
        _check_matmul_signature(root.inputs, root.results)
        if any(value.owner is not block for value in root.inputs):
            raise ValueError("structured projection requires external contraction operands")
        bias = _accumulator_consumer(root, block, bias=True) if not scaled_only else None
        if bias is not None and bias.inputs[1].owner is not block:
            raise ValueError("structured projection requires an external bias")
        start = bias if bias is not None else root
        relu = _accumulator_consumer(start, block, bias=False)
        output = start.results[0]
        scale = None
        if scaled_only or output not in outputs:
            try:
                members, scale, _ = _scaled_exit(relu if relu is not None else start, 8)
            except _CutRefused as exc:
                raise ValueError("structured projection requires an exact scaled readout") from exc
            output = members[-1].results[0]
        if relu is not None and (scale is None or min(scale_values(scale)) < 0):
            raise ValueError("negative scaling cannot commute with the device ReLU")
        element = i32 if scale is None else i8
        if output.type != TensorType(element, root.results[0].type.get_shape()):
            raise ValueError("structured projection result must preserve the contraction shape")
        lhs, rhs = root.inputs
        by_output[output] = Product((lhs.index, rhs.index), scale, relu is not None,
                                    bias.inputs[1].index if bias is not None else None)
    if not outputs or len(outputs) != len(by_output) or set(outputs) != by_output.keys():
        raise ValueError("structured projection must yield every contraction exactly once")
    products = [by_output[value] for value in outputs]
    retain = attrs.get("retain")
    if retain is not None:
        if getattr(retain, "data", None) not in ("lhs", "rhs") or len(products) < 2:
            raise ValueError("retention requires multiple products and a shared operand role")
        slot = int(retain.data == "rhs")
        if any(row.operands[slot] != products[0].operands[slot] for row in products):
            raise ValueError("retention requires the same operand on every product")
    elif len(products) != 1:
        raise ValueError("grouped projections require an explicit shared operand")
    return products


def _float_product(root, block):
    """The rounded result of a float product in a dispatch body, and what the product reads."""
    if not all(casts(value.owner, arith.ExtFOp) for value in root.inputs):
        raise ValueError("a float product requires factors that are widened just before it")
    transposed = swaps(root.inputs[1].owner.inputs[0].owner)
    factors = float_factors(root, transposed=transposed)
    if any(value.owner is not block for value in factors):
        raise ValueError("a float product requires external factors")
    return FloatProduct(tuple(value.index for value in factors), None, False, transposed=transposed)


def check_mapping(dispatch, products, design, *, attributes=None):
    from merlin.compiler.interface import InterfaceError
    from merlin.contracts.numerics.arithmetic import bounded_signed_dot
    from merlin.contracts.numerics.readout import SCALED

    attrs = dispatch.attributes if attributes is None else attributes
    mapping = attrs["mapping"].data
    if design is None or mapping not in design.software["mappings"]:
        raise InterfaceError("structured projection requires a declared mapping")
    if any(isinstance(product, FloatProduct) for product in products):
        formats = [value.type.element_type for value in (*dispatch.operands, *dispatch.results)]
        operand, result = product_formats(design).get(mapping, (None, None))
        if formats != [operand] * len(dispatch.operands) + [result] or (
                products[0].transposed and not design.software["mappings"][mapping]["transpose_weights"]):
            raise InterfaceError("a float product requires a mapping with its formats and weight layout")
        return
    bindings = design.software["readout_bindings"].get(mapping, {})
    lengths = set()
    for product in products:
        lhs, rhs = (dispatch.operands[i].type.get_shape() for i in product.operands)
        if min(*lhs, *rhs) < 1:
            raise InterfaceError("structured projection requires a bounded signed-dot mapping")
        lengths.add(lhs[-1])
    if not all(bounded_signed_dot(design, mapping, k) for k in lengths):
        raise InterfaceError("structured projection requires a bounded signed-dot mapping")
    for scale, relu in {(product.scale, product.relu) for product in products}:
        if not any(
            design.numerics["readouts"][name]["steps"] == ([] if scale is None else SCALED)
            and (not relu or "relu_after_narrow" in binding)
            and (not isinstance(scale, GroupedScale) or scale.fits(binding["scale_columns"]))
            for name, binding in bindings.items()
        ):
            raise InterfaceError("structured projection requires a matching declared readout")
    if any(product.bias is not None for product in products) and not any("bias_preload" in row for row in bindings.values()):
        raise InterfaceError("structured projection requires a declared bias preload")
    if retain := attrs.get("retain"):
        spec = design.software["mappings"][mapping]
        if retain.data not in spec["retained_inputs"]:
            raise InterfaceError("structured projection requires a declared retained operand")
        storage = design.tile_storage(mapping)["bytes"]
        result = spec["result_storage"]
        m, n, _ = spec["tile"]
        reduction = design.numerics["reductions"][spec["reduction"]]
        bits = design.numerics["formats"][reduction["accumulator"]]["bits"]
        storage[result] += ((m * n * bits + 7) // 8) * (len(products) - 1)
        if any(size > design.memory(name)["bytes"] for name, size in storage.items()):
            raise InterfaceError("structured projection exceeds the mapping's storage capacity")
