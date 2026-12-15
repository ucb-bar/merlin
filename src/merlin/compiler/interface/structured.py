"""Standard MLIR bodies for verified window and scaled projection dispatches."""

from __future__ import annotations

from dataclasses import dataclass
from math import prod

from xdsl.dialects import arith, tensor
from xdsl.dialects.builtin import AffineMapAttr, ArrayAttr, DictionaryAttr, IntegerAttr, TensorType, i8, i32, i64
from xdsl.dialects.linalg.attrs import IteratorTypeAttr
from xdsl.dialects.linalg.ops import GenericOp, YieldOp
from xdsl.ir import Block, Region
from xdsl.ir.affine import AffineExpr, AffineMap

from merlin.compiler.discovery.contraction import _CutRefused, _accumulator_consumer, _scaled_exit
from merlin.compiler.frontend import ir
from merlin.compiler.interface.window import attributes, decode_geometry


@dataclass(frozen=True)
class Product:
    operands: tuple[int, int]
    scale: float
    relu: bool


def _zero(block, shape, element):
    zero = arith.ConstantOp.from_int_and_width(0, element)
    splat = tensor.SplatOp(zero.result, [], TensorType(element, shape))
    block.add_ops([zero, splat])
    return splat.result


def _collapse(block, value, groups):
    shape = value.type.get_shape()
    op = tensor.CollapseShapeOp.create(
        operands=[value],
        result_types=[TensorType(value.type.element_type, [prod(shape[i] for i in group) for group in groups])],
        properties={"reassociation": ArrayAttr(ArrayAttr(IntegerAttr(i, i64) for i in group) for group in groups)},
    )
    block.add_op(op)
    return op.result


def _window(block, conv):
    """Build a signed window reduction over the source tensors, with spatial padding."""
    image, weight = block.args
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
    body = Block(arg_types=[i8, i8, i32])
    lhs, rhs = (arith.ExtSIOp(arg, i32) for arg in body.args[:2])
    product = arith.MuliOp(lhs, rhs)
    added = arith.AddiOp(product, body.args[2])
    body.add_ops([lhs, rhs, product, added, YieldOp(added.result)])
    compute = GenericOp(
        [image, weight], [init], Region(body),
        [AffineMapAttr(AffineMap(7, 0, tuple(indices))) for indices in maps],
        [IteratorTypeAttr.parallel()] * 4 + [IteratorTypeAttr.reduction()] * 3,
        [init.type],
    )
    block.add_op(compute)
    groups = ((0,), (1, 2, 3)) if conv.transpose_output else ((0, 1, 2), (3,))
    return _collapse(block, compute.results[0], groups)


def window_body(block, conv, end):
    result = _window(block, conv)
    block.add_op(end([result]))
    return DictionaryAttr(attributes(conv))


def window(dispatch):
    """Validate that the window contract agrees with the structured computation."""
    geometry = dispatch.attributes.get("window")
    if not isinstance(geometry, DictionaryAttr) or len(dispatch.operands) != 2 or len(dispatch.results) != 1:
        raise ValueError("structured convolution requires window metadata, image, weights and one result")
    conv = decode_geometry(geometry.data, dispatch.operands, dispatch.results[0])
    block = dispatch.regions[0].block
    expected = Block(arg_types=block.arg_types)
    value = _window(expected, conv)
    terminator = block.last_op.clone({block.last_op.operands[0]: value})
    expected.add_op(terminator)
    if (not expected.is_structurally_equivalent(block)
            or any(a.result_types != b.result_types for a, b in zip(expected.walk(), block.walk(), strict=True))):
        raise ValueError("structured window body disagrees with its geometry, operand layout or yield")
    return conv


def projections(dispatch):
    """Recover the operand roles and exact device readout from the standard SSA body."""
    from merlin.compiler.interface import _check_matmul_signature

    block = dispatch.regions[0].block
    by_output = {}
    for root in block.ops:
        if not ir.integer_contraction(root):
            continue
        _check_matmul_signature(root.inputs, root.results)
        if any(value.owner is not block for value in root.inputs):
            raise ValueError("structured projection requires external contraction operands")
        relu = _accumulator_consumer(root, block, bias=False)
        try:
            members, scale, _ = _scaled_exit(relu if relu is not None else root, 8)
        except _CutRefused as exc:
            raise ValueError("structured projection requires an exact scaled readout") from exc
        if relu is not None and scale < 0:
            raise ValueError("negative scaling cannot commute with the device ReLU")
        output = members[-1].results[0]
        if output.type != TensorType(i8, root.results[0].type.get_shape()):
            raise ValueError("structured projection readout must preserve the contraction shape")
        lhs, rhs = root.inputs
        by_output[output] = Product((lhs.index, rhs.index), scale, relu is not None)
    outputs = tuple(block.last_op.operands)
    if not outputs or len(outputs) != len(by_output) or set(outputs) != by_output.keys():
        raise ValueError("structured projection must yield every contraction exactly once")
    products = [by_output[value] for value in outputs]
    retain = dispatch.attributes.get("retain")
    if retain is not None:
        if getattr(retain, "data", None) not in ("lhs", "rhs") or len(products) < 2:
            raise ValueError("retention requires multiple products and a shared operand role")
        slot = int(retain.data == "rhs")
        if any(row.operands[slot] != products[0].operands[slot] for row in products):
            raise ValueError("retention requires the same operand on every product")
    elif len(products) != 1:
        raise ValueError("grouped projections require an explicit shared operand")
    return products


def check_mapping(dispatch, products, design):
    from merlin.compiler.interface import InterfaceError
    from merlin.contracts.numerics.arithmetic import bounded_signed_dot
    from merlin.contracts.numerics.readout import SCALED

    mapping = dispatch.attributes["mapping"].data
    if design is None or mapping not in design.software["mappings"]:
        raise InterfaceError("structured projection requires a declared mapping")
    bindings = design.software["readout_bindings"].get(mapping, {})
    lengths = set()
    for product in products:
        lhs, rhs = (dispatch.operands[i].type.get_shape() for i in product.operands)
        if min(*lhs, *rhs) < 1:
            raise InterfaceError("structured projection requires a bounded signed-dot mapping")
        lengths.add(lhs[-1])
    if not all(bounded_signed_dot(design, mapping, k) for k in lengths):
        raise InterfaceError("structured projection requires a bounded signed-dot mapping")
    relu = any(product.relu for product in products)
    if not any(
        design.numerics["readouts"][name]["steps"] == SCALED
        and (not relu or "relu_after_narrow" in binding)
        for name, binding in bindings.items()
    ):
        raise InterfaceError("structured projection requires a matching declared scaled readout")
    if retain := dispatch.attributes.get("retain"):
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
