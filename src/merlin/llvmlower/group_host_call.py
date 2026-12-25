"""The host side of a group call under the logical kernel ABI: what the call passes and reads back.

A routed group's kernel interface names every pointer it takes. This module supplies each from the
host program, the way a runner-owned capsule harness does: the activation (or, for a convolution the
capture gathered on the host, the image before the gather, in the interface's layout), the stored
weight laid out as the device program holds it, the folded bias as a constant, and destinations in the
device's ``[positions, features]`` layout read back to the capture's own. Whatever fed only the routed
group is erased afterwards. A value with no host source is refused by name.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any


def _prepack_arrays(groups, capture) -> tuple[dict | None, dict[int, dict[str, Any]], dict[str, Any], str]:
    """``(record, rows by group, arrays, "")`` of the prepack, or ``(None, {}, {}, reason)``.

    The host sources a logical-ABI call passes for a group's constant interface values. One
    definition: the same :func:`merlin.xdsl_dialects.lowering.group_prepack.prepack` the sidecar
    records."""
    if capture is None:
        return None, {}, {}, "no capture was given, so no weights manifest could be read and no bias folded"
    beside = Path(capture)
    beside = beside if beside.is_dir() else beside.parent
    manifest = next(iter(sorted(beside.glob("*.manifest.json"))), None)
    weights = next(iter(sorted(beside.glob("*.safetensors"))), None)
    if manifest is None or weights is None:
        return None, {}, {}, f"no weights manifest and safetensors pair beside {beside}"
    from merlin.xdsl_dialects.lowering import group_prepack as GP

    try:
        result = GP.prepack(groups, manifest, weights, device_layout=True)
    except Exception as error:  # noqa: BLE001 -- named, never a silently absent prepack
        return None, {}, {}, f"prepack: {type(error).__name__}: {error}"
    rows = {int(row["group"]): row for row in result["record"]["groups"]}
    return result["record"], rows, result["arrays"], ""


def _routed_prepack(record, groups):
    """Select the actual calls from the immutable pre-mutation preparation record."""
    if record is None or not groups:
        return None
    selected = {group.index for group in groups}
    rows = [row for row in record["groups"] if row["group"] in selected]
    skipped = [row for row in record["skipped"] if row["group"] in selected]
    return {
        **record,
        "groups": rows,
        "skipped": skipped,
        "folded_bias_elements": sum(row.get("bias", {}).get("elements", 0) for row in rows),
        "device_weights": sum("array" in (row.get("weight") or {}) for row in rows),
    }


def _constant_tensor(array, element_type):
    """``arith.constant`` holding ``array`` as a dense tensor of ``element_type``."""
    import numpy as np
    from xdsl.dialects import arith
    from xdsl.dialects.builtin import BytesAttr, DenseIntOrFPElementsAttr, IntegerType, Signedness, TensorType

    shape = [int(v) for v in array.shape]
    tensor_type = TensorType(element_type, shape)
    if (
        type(array) is np.ndarray
        and isinstance(element_type, IntegerType)
        and element_type.width.data in (8, 16, 32, 64)
        and array.dtype.kind in "iu"
        and array.dtype.itemsize * 8 == element_type.width.data
        and (
            element_type.signedness.data == Signedness.SIGNLESS
            or array.dtype.kind == ("u" if element_type.signedness.data == Signedness.UNSIGNED else "i")
        )
    ):
        # xDSL's integer storage is little-endian. Matching-width integer
        # arrays already carry its normalized bits, including unsigned values
        # normalized to the signed representation of signless integers.
        payload = np.ascontiguousarray(array, dtype=np.dtype(element_type.format)).tobytes()
        return arith.ConstantOp(DenseIntOrFPElementsAttr(tensor_type, BytesAttr(payload)))
    values = [int(v) for v in array.reshape(-1).tolist()]
    return arith.ConstantOp(DenseIntOrFPElementsAttr.from_list(tensor_type, values))


class _NotAGather(Exception):
    """The activation is not a host-side window gather; the group keeps its stated contraction."""


def _owner(value):
    from xdsl.ir import Operation

    owner = getattr(value, "owner", None)
    return owner if isinstance(owner, Operation) else None


def _ints(op, key: str) -> list[int] | None:
    from merlin.xdsl_dialects.lowering.group_command import _attr_ints

    return _attr_ints(op, key)


def _int_attr(op, key: str) -> int | None:
    from merlin.common import mlir_query as mq

    for table in mq._attr_tables(op):  # noqa: SLF001 -- the shared property/attribute reader
        raw = getattr(table.get(key), "value", None)
        if raw is not None and hasattr(raw, "data"):
            return int(raw.data)
    return None


def _shape(value) -> list[int]:
    from merlin.common import mlir_query as mq

    return [int(v) for v in mq.type_shape_dtype(value.type)[0]]


def through_identity_copy(value, gather_ops: list):
    """``value`` read back through one value-preserving element copy, or ``value`` unchanged.

    A capture may spell a materialising clone between two layout steps of a gather as a
    ``linalg.generic`` that only copies its input. It is transparent only when nothing about the
    data can change: exactly one input and one init, identity indexing maps over an all-parallel
    iteration space, a body that is a single ``linalg.yield`` of the INPUT element (not the init),
    and an input of exactly the result's type (no widening, narrowing or reshape). Anything else is
    returned unchanged, so the caller's own structural checks decide (and refuse) it."""
    from merlin.kernels import shapes as KS

    op = _owner(value)
    if op is None or op.name != "linalg.generic" or len(op.results) != 1 or len(op.operands) != 2:
        return value
    inputs, outputs = getattr(op, "inputs", None), getattr(op, "outputs", None)
    if inputs is None or outputs is None or len(inputs) != 1 or len(outputs) != 1:
        return value
    source = op.operands[0]
    if source.type != op.results[0].type or op.operands[1].type != op.results[0].type:
        return value
    rank = len(_shape(op.results[0]))
    maps, kinds = KS.indexing_maps(op), KS._iterator_types(op)  # noqa: SLF001 -- the shared readers
    if (
        maps is None
        or kinds is None
        or len(maps) != 2
        or kinds != ["parallel"] * rank
        or any([KS._dim_position(expr) for expr in m] != list(range(rank)) for m in maps)  # noqa: SLF001
    ):
        return value
    if len(op.regions) != 1 or len(op.regions[0].blocks) != 1:
        return value
    block = op.regions[0].blocks[0]
    body = list(block.ops)
    if (
        len(body) != 1
        or body[0].name != "linalg.yield"
        or len(body[0].operands) != 1
        or len(block.args) != 2
        or body[0].operands[0] is not block.args[0]
    ):
        return value
    gather_ops.append(op)
    init = _owner(op.operands[1])
    if init is not None and init.name == "tensor.empty":
        gather_ops.append(init)
    return source


def _gathered_piece(value, gather_ops: list):
    """One ``[positions, channels]`` piece of a host-side window gather, read back to its image.

    The capture's spelling: strided ``tensor.extract_slice``s of an NCHW image (taking every channel of
    its single batch), an NCHW->NHWC ``linalg.transpose``, a ``collapse_shape`` to one axis and an
    ``expand_shape`` to ``[positions, channels]``; a pure element copy between the transpose and the
    collapse is read through (:func:`through_identity_copy`). Returns ``(image, (offset_h, offset_w),
    (stride_h, stride_w), (rows, cols), channels)``; raises :class:`_NotAGather` for anything else."""
    expand = _owner(value)
    if expand is None or expand.name != "tensor.expand_shape" or len(_shape(value)) != 2:
        raise _NotAGather("not an expand to [positions, channels]")
    collapse = _owner(expand.operands[0])
    if collapse is None or collapse.name != "tensor.collapse_shape" or len(_shape(collapse.results[0])) != 1:
        raise _NotAGather("not a flattened view")
    transpose = _owner(through_identity_copy(collapse.operands[0], gather_ops))
    if transpose is None or transpose.name != "linalg.transpose" or _ints(transpose, "permutation") != [0, 2, 3, 1]:
        raise _NotAGather("not an NCHW->NHWC transpose")
    gather_ops += [expand, collapse, transpose]
    init = _owner(transpose.operands[1])
    if init is not None and init.name == "tensor.empty":
        gather_ops.append(init)
    slices, current = [], transpose.operands[0]
    while (op := _owner(current)) is not None and op.name == "tensor.extract_slice":
        offsets, sizes, strides = _ints(op, "static_offsets"), _ints(op, "static_sizes"), _ints(op, "static_strides")
        if offsets is None or sizes is None or strides is None or len(offsets) != 4 or len(op.operands) != 1:
            raise _NotAGather("a slice is not static")
        slices.append((offsets, strides))
        gather_ops.append(op)
        current = op.operands[0]
    image_shape = _shape(current)
    viewed = _shape(transpose.operands[0])
    if len(image_shape) != 4 or image_shape[0] != 1 or len(viewed) != 4:
        raise _NotAGather("the gathered tensor is not one NCHW image")
    offset, stride = [0, 0, 0, 0], [1, 1, 1, 1]
    for offsets, strides in reversed(slices):  # outermost first: each inner slice reads the outer one
        offset = [offset[i] + offsets[i] * stride[i] for i in range(4)]
        stride = [stride[i] * strides[i] for i in range(4)]
    if offset[:2] != [0, 0] or stride[1] != 1 or viewed[:2] != [1, image_shape[1]]:
        raise _NotAGather("a piece does not take every channel of the single image")
    return current, (offset[2], offset[3]), (stride[2], stride[3]), (viewed[2], viewed[3]), image_shape[1]


def _plain_column_concat(owner, rows: int, reduced: int) -> bool:
    """A complete rank-two argument/slice assembly is not a spatial gather.

    Do not infer this for arbitrary computed/view pieces: ambiguous or mixed
    window gathers retain the existing refusal. Every slice preserves the full
    row axis and reads a static, in-bounds column interval of a rank-two input.
    """
    from xdsl.ir import BlockArgument

    if owner.name != "tensor.concat" or _int_attr(owner, "dim") != 1 or len(owner.results) != 1:
        return False
    if _shape(owner.results[0]) != [rows, reduced] or not owner.operands:
        return False
    total = 0
    for piece in owner.operands:
        shape = _shape(piece)
        if len(shape) != 2 or shape[0] != rows or shape[1] < 1:
            return False
        total += shape[1]
        seen = set()
        while (op := _owner(piece)) is not None and op.name == "tensor.extract_slice":
            if id(op) in seen or len(op.operands) != 1:
                return False
            seen.add(id(op))
            offsets, sizes, strides = (
                _ints(op, "static_offsets"),
                _ints(op, "static_sizes"),
                _ints(op, "static_strides"),
            )
            source = _shape(op.operands[0])
            if (
                len(source) != 2
                or source[0] != rows
                or offsets is None
                or sizes != _shape(piece)
                or len(offsets) != 2
                or offsets[0] != 0
                or strides != [1, 1]
                or offsets[1] < 0
                or offsets[1] + sizes[1] > source[1]
            ):
                return False
            piece = op.operands[0]
        if not isinstance(piece, BlockArgument) or len(_shape(piece)) != 2:
            return False
    return total == reduced


def _host_window_gather(activation, rows: int, reduced: int):
    """The convolution a host-side window gather feeds, read from the module, or ``None``.

    ``None`` when the activation is not a gather (a plain contraction keeps its statement). A gather
    whose pre-gather image cannot be identified exactly raises :class:`ValueError` naming why: routing
    it as a contraction would hand the device the host's patch matrix. Returns the image BEFORE the
    gather and its padding, the window geometry, the reduction's order as the gather lays it out
    (``(tap_h, tap_w)`` per piece, channels innermost), and every op the gather consists of."""
    import numpy as np

    owner = _owner(activation)
    if owner is None:
        return None
    gather_ops: list = []
    pieces = list(owner.operands) if owner.name == "tensor.concat" else [activation]
    if owner.name == "tensor.concat":
        if _int_attr(owner, "dim") != 1:
            raise ValueError("the patch matrix concatenates its pieces along an axis other than the reduction")
        gather_ops.append(owner)
    try:
        read = [_gathered_piece(piece, gather_ops) for piece in pieces]
    except _NotAGather as why:
        if owner.name == "tensor.concat":
            if _plain_column_concat(owner, rows, reduced):
                return None
            raise ValueError(f"the activation is a concatenated gather whose image cannot be read back: {why}") from why
        return None
    images = {id(image) for image, *_rest in read}
    if len(images) != 1 or len({(s, size, ch) for _i, _o, s, size, ch in read}) != 1:
        raise ValueError("the gather's pieces do not read one image with one stride and one extent")
    source, _o, (sh, sw), (ho, wo), channels = read[0]
    taps = [offset for _i, offset, *_rest in read]
    tap_h, tap_w = sorted({h for h, _w in taps}), sorted({w for _h, w in taps})
    kh, kw = len(tap_h), len(tap_w)
    if tap_h != list(range(kh)) or tap_w != list(range(kw)) or len(set(taps)) != len(taps) or len(taps) != kh * kw:
        raise ValueError(f"the gather's taps {taps} are not a dense window starting at the padded origin")
    padded = _shape(source)
    if (padded[2] - kh) // sh + 1 != ho or (padded[3] - kw) // sw + 1 != wo:
        raise ValueError("the gather's extents do not follow from its window and stride")
    if ho * wo != rows or kh * kw * channels != reduced:
        raise ValueError("the gather's positions or reduction disagree with the contraction")
    image, pads = source, [0, 0, 0, 0]
    pad = _owner(source)
    if pad is not None and pad.name == "tensor.insert_slice":
        offsets, sizes, strides = _ints(pad, "static_offsets"), _ints(pad, "static_sizes"), _ints(pad, "static_strides")
        fill = _owner(pad.operands[1])
        value = _owner(fill.operands[0]) if fill is not None and fill.name == "tensor.splat" else None
        constant = getattr(value.properties.get("value"), "value", None) if value is not None else None
        if (
            offsets is None
            or sizes is None
            or strides != [1, 1, 1, 1]
            or offsets[:2] != [0, 0]
            or constant is None
            or int(constant.data) != 0
        ):
            raise ValueError("the gathered image is padded by something other than a static zero insertion")
        image = pad.operands[0]
        top, left = offsets[2], offsets[3]
        pads = [top, left, padded[2] - top - sizes[2], padded[3] - left - sizes[3]]
        gather_ops += [pad, fill, value]
    height, width = _shape(image)[2], _shape(image)[3]
    # The reduction's order as the gather lays it out, against the entry's [tap_h, tap_w, channel].
    order = np.array([((h * kw + w) * channels + ch) for h, w in taps for ch in range(channels)], dtype=np.int64)
    return {
        "image": image,
        "window": {
            "ci": channels,
            "Himg": height,
            "Wimg": width,
            "kh": kh,
            "kw": kw,
            "stride": [sh, sw],
            "padding": pads,
        },
        "rows": order,
    }


#: The host-gather recognition, shared by the group statement (``group_command.program``) and the route.
host_window_gather = _host_window_gather


def _nhwc(image) -> list:
    """``[empty, transpose]`` giving ``image`` (NCHW) in the convolution interface's NHWC layout."""
    from xdsl.dialects import tensor
    from xdsl.dialects.builtin import DenseArrayBase, TensorType, i64
    from xdsl.dialects.linalg.ops import TransposeOp

    n, c, h, w = _shape(image)
    element = image.type.get_element_type()
    out = TensorType(element, [n, h, w, c])
    empty = tensor.EmptyOp((), out)
    return [empty, TransposeOp(image, empty.results[0], DenseArrayBase.from_list(i64, [0, 2, 3, 1]), out)]


def _nhwc_matrix(value) -> list:
    """``[empty, transpose, collapse]`` giving an NCHW ``value`` as the ``[positions, channels]`` matrix
    an elementwise interface declares (positions in row-major ``(h, w)`` order)."""
    from xdsl.dialects import tensor
    from xdsl.dialects.builtin import ArrayAttr, IntegerAttr, TensorType, i64

    n, c, h, w = _shape(value)
    empty, transpose = _nhwc(value)
    groups = ArrayAttr([ArrayAttr([IntegerAttr(i, i64) for i in (0, 1, 2)]), ArrayAttr([IntegerAttr(3, i64)])])
    collapse = tensor.CollapseShapeOp(
        operands=[transpose.results[0]],
        result_types=[TensorType(value.type.get_element_type(), [n * h * w, c])],
        properties={"reassociation": groups},
    )
    return [empty, transpose, collapse]


def _contiguous_result_views(group, members, device):
    """Prove the root's complete ordered result path, retaining only its static views.

    Arithmetic admission remains the group's ordinary source/readout proof. Here each intervening
    pointwise stage must additionally preserve coordinates; equal element counts alone prove nothing.
    """
    from math import prod

    from xdsl.dialects import tensor
    from xdsl.dialects.builtin import NoneAttr, TensorType
    from xdsl.dialects.linalg.attrs import IteratorType
    from xdsl.ir.affine import AffineMap
    from xdsl.traits import is_side_effect_free

    from merlin.common import mlir_query as mq
    from merlin.xdsl_dialects.lowering import compute_groups as CG

    if group.root not in members or len(group.root.results) != 1 or _shape(group.root.results[0]) != device:
        return None
    value, views = group.root.results[0], []
    for op in members[members.index(group.root) + 1:]:
        if (
            op.parent is not group.root.parent
            or len(op.results) != 1
            or sum(operand is value for operand in op.operands) != 1
            or any(use.operation is not op for use in value.uses)
        ):
            return None
        if any(not isinstance(v.type, TensorType) or v.type.encoding != NoneAttr() for v in (value, op.results[0])):
            return None
        shape, result = _shape(value), _shape(op.results[0])
        if not shape or not result or any(n < 1 for n in (*shape, *result)):
            return None
        if isinstance(op, tensor.CollapseShapeOp | tensor.ExpandShapeOp):
            if len(op.operands) != 1 or value.type.element_type != op.results[0].type.element_type:
                return None
            expanded, collapsed = (shape, result) if isinstance(op, tensor.CollapseShapeOp) else (result, shape)
            groups = [[int(axis.value.data) for axis in group] for group in op.reassociation]
            allowed = {"reassociation"}
            if isinstance(op, tensor.ExpandShapeOp):
                allowed.add("static_output_shape")
                if list(op.static_output_shape.get_values()) != result:
                    return None
            if (
                set(op.properties) != allowed
                or any(not key.startswith("prov.") for key in op.attributes)
                or len(groups) != len(collapsed)
                or any(not group for group in groups)
                or [axis for group in groups for axis in group] != list(range(len(expanded)))
                or [prod(expanded[axis] for axis in group) for group in groups] != collapsed
            ):
                return None
            views.append(op)
        else:
            stage = CG.classify(op)
            if shape != result or stage is None or stage.kind not in (
                CG.CAST, CG.SCALE, CG.BIAS_ADD, CG.RELU, CG.CLAMP, CG.ROUND, CG.QUANTIZE,
            ):
                return None
            index = next(i for i, operand in enumerate(op.operands) if operand is value)
            if mq.op_name(op) == "quant_ext.quantize_per_tensor":
                if index != 0 or len(op.operands) != 3 or op.regions:
                    return None
            elif mq.op_name(op) == "linalg.generic":
                identity = AffineMap.identity(len(shape))
                maps = op.indexing_maps.data
                body = list(op.body.block.ops)
                if (
                    index >= len(op.inputs)
                    or len(maps) != len(op.operands)
                    or maps[index].data != identity
                    or maps[-1].data != identity
                    or len(op.iterator_types) != len(shape)
                    or any(it.data != IteratorType.PARALLEL for it in op.iterator_types)
                    or not body or body[-1].name != "linalg.yield"
                    or any(not is_side_effect_free(inner) for inner in body[:-1])
                ):
                    return None
            else:
                return None
        value = op.results[0]
    return views or None


def activation_operand(value, adapters, *, transposed: bool = False) -> list:
    """The ops that lay ``value`` out as the device's ``[..., K]`` activation, or :class:`ValueError`.

    A group's operands are read before their dequantize, so every step the capture takes between the
    dequantize and the contraction has to be repeated on the integers: ``adapters`` are those steps,
    last one first (:func:`compute_groups._input_chain`). ``transposed`` adds the transpose a program
    needs whose stored tensor is the capture's left operand. An empty list means ``value`` as it is.
    """
    from xdsl.dialects import tensor
    from xdsl.dialects.builtin import DenseArrayBase, TensorType, i64
    from xdsl.dialects.linalg.ops import TransposeOp

    from merlin.xdsl_dialects.lowering import compute_groups as CG

    element, ops = value.type.get_element_type(), []

    def transpose(source, axes):
        shape = _shape(source)
        out = TensorType(element, [shape[axis] for axis in axes])
        empty = tensor.EmptyOp((), out)
        ops.extend([empty, TransposeOp(source, empty.results[0], DenseArrayBase.from_list(i64, axes), out)])
        return ops[-1].results[0]

    for op in reversed(adapters) if CG.moving_adapters(adapters) else ():
        if op.name == "linalg.transpose":
            value = transpose(value, _ints(op, "permutation"))
        elif (CG.classify(op).kind == CG.VIEW or op.name == "tensor.extract_slice") and len(op.operands) == 1:
            out = TensorType(element, _shape(op.results[0]))
            ops.append(
                type(op).create(
                    operands=[value], result_types=[out], properties=dict(op.properties), attributes=dict(op.attributes)
                )
            )
            value = ops[-1].results[0]
        elif op in CG.moving_adapters(adapters):
            raise ValueError(f"{op.name} moves an operand between its dequantize and the contraction")
    if transposed:
        if len(_shape(value)) != 2:
            raise ValueError(f"an activation of shape {_shape(value)} is not a matrix to transpose")
        transpose(value, [1, 0])
    return ops


def windowed_image(value, adapters, entry) -> list:
    """The ops that lay a windowed gather's image out for ``entry``, or :class:`ValueError`.

    ``value`` is the image before its dequantize. A convolution reads it as NHWC and forms the patches
    itself; a one-tap window is a contraction over the image's positions.
    """
    from merlin.kernels import shapes as KS
    from merlin.xdsl_dialects.lowering import compute_groups as CG

    gather = next(op for op in adapters if CG._is_windowed(op))
    maps = KS.indexing_maps(gather)
    shape = _shape(value)
    if len(shape) != 4 or shape[0] != 1 or [KS._dim_position(e) is None for e in maps[0]] != [False, False, True, True]:
        raise ValueError(f"the gathered image {shape} is not one NCHW image")
    return _nhwc(value) if entry.get("op") == "conv2d" else _nhwc_matrix(value)


def _committed_order(group, members, *, transposed: bool):
    """Where each element the device commits lands in the group's result, or ``None`` if unread.

    An array of the result's shape holding, at every place, the row-major index of that element in
    the device's ``[..., positions, features]`` before any pooling. The group's own movement is
    followed member by member, because two layouts of one square matrix have the same shape. A pool
    keeps the order of the plane it reads, so the array describes the pool's input.
    """
    import numpy as np

    from merlin.common import mlir_query as mq
    from merlin.kernels import shapes as KS
    from merlin.xdsl_dialects.lowering import compute_groups as CG

    value = group.root.results[0]
    shape = _shape(value)
    if transposed:
        shape[-2:] = shape[:-3:-1]
    order = np.arange(int(np.prod(shape, dtype=np.int64))).reshape(shape)
    if transposed:
        order = np.swapaxes(order, -1, -2)
    pooled = False
    for op in members[members.index(group.root) + 1 :]:
        stage = CG.classify(op)
        if stage is None or len(op.results) != 1 or not any(operand is value for operand in op.operands):
            return None
        moves = stage.kind in (CG.VIEW, CG.MOVEMENT)
        if moves and pooled:
            return None
        if op.name == "linalg.transpose":
            order = np.transpose(order, _ints(op, "permutation"))
        elif stage.kind == CG.VIEW:
            viewed = _shape(op.results[0])
            if min(viewed, default=1) < 0 or int(np.prod(viewed, dtype=np.int64)) != order.size:
                return None
            order = order.reshape(viewed)
        elif stage.kind in (CG.PAD, CG.POOL):
            pooled = True
        elif moves or stage.kind in (CG.REDUCTION, CG.CONTRACTION):
            return None
        elif mq.op_name(op) == "linalg.generic":
            maps = KS.indexing_maps(op)
            index = next(i for i, operand in enumerate(op.operands) if operand is value)
            if not maps or [KS._dim_position(e) for e in maps[index]] != [KS._dim_position(e) for e in maps[-1]]:
                return None
        value = op.results[0]
    return order


def _device_result(
    group, members, entry, result_type, *, elementwise: bool = False, batch: tuple = (), transposed: bool = False,
):
    """``(relayout, device_type, "")``: the type the device writes for ``entry`` and, when the group
    hands the capture that result in another layout, how the host reads it back -- or a reason.

    The device commits ``[positions, features]`` (:func:`group_command.device_output_shape`). A group
    whose own views and transpose turn that into NCHW (``[1, features, rows, cols]``; a fused pool
    after the transpose only shrinks rows and cols, which the device's pooled rows already are) gets
    the same views and transpose on the host, after the call. A non-transposed matrix may also replay
    its explicitly proved complete contiguous views through coordinate-preserving readout stages, and
    a matrix the capture holds the other way round is transposed back; any other layout is refused by
    name."""
    import numpy as np
    from xdsl.dialects import tensor
    from xdsl.dialects.builtin import ArrayAttr, DenseArrayBase, IntegerAttr, TensorType, i64
    from xdsl.dialects.linalg.ops import TransposeOp

    from merlin.xdsl_dialects.lowering import group_command as GC

    try:
        device = [int(v) for v in GC.device_output_shape(entry)]
    except GC.NoDeviceShape as why:
        return None, result_type, str(why)
    have = _shape(members[-1].results[0])
    element = result_type.get_element_type()
    device_type = TensorType(element, device)
    order = None
    if not elementwise and group.window_mean is None and group.root is not None:
        order = _committed_order(group, members, transposed=transposed)

    def ordered_as(expected) -> bool:
        return order is not None and np.array_equal(order, expected)

    count = np.arange(int(np.prod(have, dtype=np.int64)))
    if have == device or (batch and have == [*map(int, batch), *device]):
        if elementwise or group.window_mean is not None or group.root is None or ordered_as(count.reshape(have)):
            return None, result_type, ""
    if not batch and have == device[::-1] and ordered_as(count.reshape(device).T):

        def relayout(value) -> list:
            empty = tensor.EmptyOp((), result_type)
            return [empty, TransposeOp(value, empty.results[0], DenseArrayBase.from_list(i64, [1, 0]), result_type)]

        return relayout, device_type, ""
    views = (
        _contiguous_result_views(group, members, device)
        if entry.get("op") == "matmul" and not batch and not transposed else None
    )
    if views:
        def relayout(value) -> list:
            result = []
            for view in views:
                out = TensorType(element, _shape(view.results[0]))
                if isinstance(view, tensor.CollapseShapeOp):
                    op = tensor.CollapseShapeOp(
                        operands=[value], result_types=[out], properties={"reassociation": view.reassociation},
                    )
                else:
                    op = tensor.ExpandShapeOp(value, (), view.reassociation, list(out.get_shape()), out)
                result.append(op)
                value = op.results[0]
            return result

        return relayout, device_type, ""
    if group.window_mean is not None and device[1] == 1 and have in ([1, device[0]], [device[0]]):
        def relayout(value) -> list:
            groups = ArrayAttr([ArrayAttr([IntegerAttr(i, i64) for i in (0, 1)])])
            collapsed = tensor.CollapseShapeOp(
                operands=[value],
                result_types=[TensorType(element, [device[0]])],
                properties={"reassociation": groups},
            )
            if len(have) == 1:
                return [collapsed]
            expanded = tensor.ExpandShapeOp(collapsed.results[0], (), groups, [1, device[0]], result_type)
            return [collapsed, expanded]

        return relayout, device_type, ""
    positions, features = device
    # A convolution group's own movement takes the device's rows to NCHW; an elementwise group whose
    # NCHW inputs were handed over as [positions, channels] is read back the same way.
    to_nchw = elementwise
    if order is not None and order.ndim == 4 and order.shape[0] == 1 and order.shape[1] == features:
        to_nchw = ordered_as(np.arange(order.size).reshape(-1, features).T.reshape(order.shape))
    if len(have) != 4 or have[0] != 1 or have[1] != features or have[2] * have[3] != positions or not to_nchw:
        return None, result_type, f"the group hands the capture {have}, not the device's {device} or its NCHW view"
    nhwc = TensorType(element, [1, have[2], have[3], features])

    def relayout(value) -> list:
        groups = ArrayAttr([ArrayAttr([IntegerAttr(i, i64) for i in (0, 1, 2)]), ArrayAttr([IntegerAttr(3, i64)])])
        expand = tensor.ExpandShapeOp(value, (), groups, [1, have[2], have[3], features], nhwc)
        empty = tensor.EmptyOp((), result_type)
        transpose = TransposeOp(
            expand.results[0], empty.results[0], DenseArrayBase.from_list(i64, [0, 3, 1, 2]), result_type
        )
        return [expand, empty, transpose]

    return relayout, device_type, ""


def _add_seed(value, seed) -> list:
    """``[empty, add]`` giving ``value + seed`` element by element, in their one integer type."""
    from xdsl.dialects import arith

    return _pointwise([value, seed], lambda left, right: [arith.AddiOp(left, right)])


def _clamp(value, low: int, high: int) -> list:
    """``[empty, clamp]`` giving ``min(max(value, low), high)`` element by element, for signed integers."""
    from xdsl.dialects import arith

    def body(element):
        least, most = (arith.ConstantOp.from_int_and_width(bound, element.type) for bound in (low, high))
        raised = arith.MaxSIOp(element, least)
        return [least, most, raised, arith.MinSIOp(raised, most)]

    return _pointwise([value], body)


def _pointwise(values, body) -> list:
    """``[empty, generic]`` applying ``body`` to ``values`` of one type; its last operation is the result."""
    from xdsl.dialects import linalg, tensor
    from xdsl.dialects.builtin import AffineMapAttr
    from xdsl.ir import Block, Region
    from xdsl.ir.affine import AffineMap

    kind = values[0].type
    rank = len(_shape(values[0]))
    empty = tensor.EmptyOp((), kind)
    block = Block(arg_types=[kind.get_element_type()] * (len(values) + 1))
    ops = body(*block.args[:-1])
    block.add_ops([*ops, linalg.YieldOp(ops[-1].results[0])])
    generic = linalg.GenericOp(
        values,
        [empty.results[0]],
        Region(block),
        [AffineMapAttr(AffineMap.identity(rank))] * (len(values) + 1),
        [linalg.IteratorTypeAttr(linalg.IteratorType.PARALLEL)] * rank,
        [kind],
    )
    return [empty, generic]


#: Value-semantic ops that compute nothing but their result: erased once nothing reads them.
_PURE = frozenset(
    {
        "arith.constant",
        "linalg.fill",
        "linalg.generic",
        "linalg.transpose",
        "tensor.collapse_shape",
        "tensor.concat",
        "tensor.empty",
        "tensor.expand_shape",
        "tensor.extract_slice",
        "tensor.insert_slice",
        "tensor.splat",
    }
)


def _erase_dead(ops) -> None:
    """Erase the pure ops among ``ops`` -- and, transitively, their producers -- that nothing reads."""
    pending = [op for op in ops if op is not None]
    while pending:
        op = pending.pop()
        if op.parent is None or op.name not in _PURE or any(result.uses for result in op.results):
            continue
        producers = [_owner(value) for value in op.operands]
        op.detach()
        op.erase()
        pending.extend(producer for producer in producers if producer is not None)


def _logical_group_call(group, stated, entry, pair, row, arrays, why_no_prepack, *, weight_rows=None, bind_weight=None):
    """``(operands, constants, roles, "")`` -- what a logical-ABI group call passes besides its
    destination, in call order -- or ``(None, (), (), reason)``.

    The activation and the stored weight come from the module (the weight as the device program holds
    it: the prepack's laid-out copy when the program transposes or reorders the stored tensor); a fused
    bias is the prepack's folded accumulator-domain constant. An interface value with no host source is
    named in the reason rather than dropped from the call. ``bind_weight(array, element_type)``, when
    given, supplies the laid-out weight as a value (:class:`merlin.llvmlower.blob_weights.WeightArgs`)
    instead of an ``arith.constant``."""
    if group.window_mean is not None:
        from xdsl.dialects import tensor
        from xdsl.dialects.builtin import ArrayAttr, IntegerAttr, TensorType, i64

        rows, window = int(group.window_mean["rows"]), int(group.window_mean["window"])
        shape = _shape(pair[0])
        if shape == [rows, window]:
            activation, views = pair[0], []
        elif len(shape) == 4 and shape[0] == 1 and shape[1] == rows and shape[2] * shape[3] == window:
            groups = ArrayAttr(
                [
                    ArrayAttr([IntegerAttr(i, i64) for i in (0, 1)]),
                    ArrayAttr([IntegerAttr(i, i64) for i in (2, 3)]),
                ]
            )
            collapse = tensor.CollapseShapeOp(
                operands=[pair[0]],
                result_types=[TensorType(pair[0].type.get_element_type(), [rows, window])],
                properties={"reassociation": groups},
            )
            activation, views = collapse.results[0], [collapse]
        else:
            return None, (), (), f"window mean activation shape {shape} is not [{rows}, {window}]"
        weight_row = (row or {}).get("weight") or {}
        laid_out = arrays.get(weight_row.get("array")) if isinstance(weight_row.get("array"), str) else None
        if laid_out is None or list(laid_out.shape) != [window, 1] or not bool((laid_out == 1).all()):
            return None, (), (), "window mean prepack has no exact constant-one operand"
        ones = _constant_tensor(laid_out, activation.type.get_element_type())
        return [activation, ones.results[0]], [*views, ones], ["input_0", "weight_0"], ""
    if stated.stored_operand is None:
        # AN ACTIVATION IN THE STATIONARY SLOT binds where a weight would (as the whole-program route binds
        # it): a contraction stated with a stationary activation holds its right operand in the weight
        # role, packed and evicted within the call, so the call hands this per-inference tensor over as
        # that operand. Any other two-input group (a residual add) states both operands as inputs.
        from merlin.xdsl_dialects.lowering import group_command as GC

        second = "weight_0" if GC.stationary_is_activation(entry) else "input_1"
        return _with_logical_bias(entry, [pair[0], pair[1]], [], ["input_0", second], row, arrays, why_no_prepack)
    operands, constants, roles = [pair[0]], [], ["input_0", "weight_0"]
    weight_row = (row or {}).get("weight") or {}
    laid_out = arrays.get(weight_row.get("array")) if isinstance(weight_row.get("array"), str) else None
    from merlin.xdsl_dialects.lowering import compute_groups as CG

    adapters, _dequantize, _dtype = CG._input_chain(list(group.root.operands)[stated.stored_operand])
    relaid = bool(
        stated.transposed or stated.column_order or weight_rows is not None or CG.moving_adapters(adapters)
    )
    if laid_out is not None and weight_rows is not None:
        # The rows a host gather laid out as (its taps, channels) go to the convolution interface's
        # [tap_h, tap_w, channel] order.
        reordered = laid_out.copy()
        reordered[weight_rows] = laid_out
        laid_out = reordered
    from xdsl.ir import BlockArgument

    # A WEIGHT THE HOST WOULD RE-LAY OUT ON EVERY INFERENCE (a transpose or view of the stored argument)
    # is read from the prepack's copy: the same bytes, computed once from the same weights file.
    computed_on_host = not isinstance(pair[1], BlockArgument)
    if laid_out is not None and (relaid or computed_on_host or list(laid_out.shape) != list(pair[1].type.get_shape())):
        if bind_weight is not None:
            operands.append(bind_weight(laid_out, pair[1].type.get_element_type()))
        else:
            constant = _constant_tensor(laid_out, pair[1].type.get_element_type())
            constants.append(constant)
            operands.append(constant.results[0])
    elif relaid:
        why = weight_row.get("refused") or why_no_prepack or "the prepack laid out no weight for this group"
        return None, (), (), f"interface value weight_0 has no host source in the program's layout: {why}"
    else:
        operands.append(pair[1])
    return _with_logical_bias(entry, operands, constants, roles, row, arrays, why_no_prepack)


def _with_logical_bias(entry, operands, constants, roles, row, arrays, why_no_prepack):
    """Append the prepack's declared signed integer bias for either operand ownership form."""
    from xdsl.dialects.builtin import IntegerType

    if "bias_add" in (entry.get("epilogue") or ()):
        bias_row = (row or {}).get("bias") or {}
        folded = arrays.get(bias_row.get("array")) if isinstance(bias_row.get("array"), str) else None
        if folded is None:
            why = why_no_prepack or "the prepack folded no bias for this group"
            return None, (), (), f"interface value bias_0 has no host source: {why}"
        if folded.dtype.kind != "i":
            return None, (), (), "interface value bias_0 is not a signed accumulator-domain integer"
        constant = _constant_tensor(folded.reshape(-1), IntegerType(folded.dtype.itemsize * 8))
        constants.append(constant)
        operands.append(constant.results[0])
        roles.append("bias_0")
    return operands, constants, roles, ""


def _reassociation(op) -> str:
    from merlin.common import mlir_query as mq

    for table in mq._attr_tables(op):  # noqa: SLF001 -- the shared property/attribute reader
        if table.get("reassociation") is not None:
            return str(table["reassociation"])
    return ""


def cancel_relayouts(views) -> dict[str, int]:
    """Carry the device's layout between device groups: cancel the relayouts the route inserted.

    The route reads each device result back to the capture's NCHW and hands each device input over
    in NHWC (or as ``[positions, channels]``). Where one device group's result feeds the next, that is
    a transpose followed by its inverse. Every such pair among ``views`` (the ops the route inserted)
    is replaced by the value it started from, and a ``collapse_shape`` of the ``expand_shape`` it undoes
    by the original value -- both exact identities, so the program computes the same elements. A
    relayout whose value also reaches a host op keeps that consumer; only what nothing reads any more
    is removed, so a single relayout survives at each true host boundary."""
    cancelled = folded = 0
    for op in list(views):
        if op.parent is None or op.name != "linalg.transpose":
            continue
        before = _owner(op.operands[0])
        if before is None or before.name != "linalg.transpose" or before.parent is None:
            continue
        outer, inner = _ints(op, "permutation"), _ints(before, "permutation")
        if outer is None or inner is None or len(outer) != len(inner):
            continue
        if any(inner[outer[axis]] != axis for axis in range(len(outer))):
            continue
        op.results[0].replace_all_uses_with(before.operands[0])
        _erase_dead([op])
        cancelled += 1
    # One relayout per host value: two device groups reading the same host tensor share its transpose.
    seen: dict[tuple, Any] = {}
    for op in list(views):
        if op.parent is None or op.name != "linalg.transpose":
            continue
        key = (id(op.operands[0]), tuple(_ints(op, "permutation") or ()), str(op.results[0].type))
        first = seen.get(key)
        if first is None or first.parent is not op.parent:
            seen[key] = op
            continue
        position = {id(o): i for i, o in enumerate(op.parent.ops)}
        keep, drop = (first, op) if position[id(first)] < position[id(op)] else (op, first)
        drop.results[0].replace_all_uses_with(keep.results[0])
        _erase_dead([drop])
        seen[key] = keep
        cancelled += 1
    for op in list(views):
        if op.parent is None or op.name != "tensor.collapse_shape":
            continue
        source = _owner(op.operands[0])
        if source is None or source.name != "tensor.expand_shape" or source.parent is None:
            continue
        if source.operands[0].type != op.results[0].type or _reassociation(source) != _reassociation(op):
            continue
        op.results[0].replace_all_uses_with(source.operands[0])
        _erase_dead([op])
        folded += 1
    return {"transposes_cancelled": cancelled, "views_folded": folded}
