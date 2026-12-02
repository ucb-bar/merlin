"""Exact compile-time movement and ordered scans of declared tensor constants.

These operations read only compiler-owned bytes. They do not interpret runtime
regions, change numerical policies or erase physical storage obligations.
"""

from itertools import product
from math import prod

from .model import IndexMap, TensorType, pointwise_identity_maps

OPERATIONS = frozenset(
    {
        "identity",
        "reshape",
        "gather",
        "concat",
        "i64_cumsum",
        "i64_min_value",
        "i64_reduce_add",
        "ordered_f32_scan_f64",
        "bucketize",
    }
)


def _bucketize(node, operands, payloads):
    """Count boundaries exactly as the source reduction does.

    ``f32-unordered-boundary-count-i64-v1``: each result counts boundaries b
    with unordered ``b <= x`` (right) or ``b < x``. A NaN on either side
    satisfies an unordered predicate. No sortedness assumption is needed.
    """
    from .predicate_values import ordered_float_compare

    attrs = dict(node.attrs)
    rank = len(node.type.shape)
    if len(operands) != 2 or len(payloads) != 2 or not rank or len(operands[1].type.shape) != 1:
        raise ValueError("constant bucketize needs values and one boundary vector")
    count = operands[1].type.shape[0]
    projection = IndexMap(
        rank + 1, tuple(tuple(int(i == j) for j in range(rank + 1)) for i in range(rank)), (0,) * rank
    )
    if (
        operands[0].type != TensorType(node.type.shape, "f32", "raw-bit-pattern")
        or operands[1].type != TensorType((count,), "f32", "raw-bit-pattern")
        or node.type != TensorType(node.type.shape, "i64", "signed-i64")
        or node.index_maps != (projection, IndexMap(rank + 1, ((0,) * rank + (1,),), (0,)), projection)
        or set(attrs) != {"numeric_semantics", "right", "boundary_count"}
        or attrs["numeric_semantics"] != "f32-unordered-boundary-count-i64-v1"
        or type(attrs["right"]) is not bool
        or attrs["boundary_count"] != count
        or len(payloads[0]) != prod(node.type.shape) * 4
        or len(payloads[1]) != count * 4
    ):
        raise ValueError("constant bucketize has a different type, map or numerical policy")
    words = lambda data: [int.from_bytes(data[i : i + 4], "little") for i in range(0, len(data), 4)]  # noqa: E731
    boundaries, magnitude = words(payloads[1]), 0x7FFFFFFF
    result = bytearray()
    for value in words(payloads[0]):
        total = 0
        for boundary in boundaries:
            unordered = (value & magnitude) > 0x7F800000 or (boundary & magnitude) > 0x7F800000
            total += unordered or bool(ordered_float_compare(boundary, value, 4, "ole" if attrs["right"] else "olt"))
        result.extend(total.to_bytes(8, "little", signed=True))
    return bytes(result)


def fold_tensor(node, operands, payloads):
    if node.op == "bucketize":
        return _bucketize(node, operands, payloads)
    if node.op == "i64_min_value":
        attrs = dict(node.attrs)
        if (
            len(operands) != 1
            or len(payloads) != 1
            or node.index_maps
            or len(operands[0].type.shape) != 2
            or operands[0].type.dtype != "i64"
            or operands[0].type.numerical_policy != "signed-i64"
            or node.type != TensorType((operands[0].type.shape[0],), "i64", "signed-i64")
            or set(attrs) != {"axis", "minimum_index_bits", "numeric_semantics"}
            or attrs["axis"] != 1
            or attrs["numeric_semantics"] != "signed-i64-min-first-index-v1"
            or type(attrs["minimum_index_bits"]) is not int
            or not 1 <= attrs["minimum_index_bits"] <= 64
            or operands[0].type.shape[1] < 1
            or operands[0].type.shape[1] >= 1 << attrs["minimum_index_bits"]
            or len(payloads[0]) != prod(operands[0].type.shape) * 8
        ):
            raise ValueError("constant i64 minimum has different axis, geometry or signed policy")
        rows, columns = operands[0].type.shape
        result = bytearray()
        for row in range(rows):
            words = [
                int.from_bytes(
                    payloads[0][(row * columns + col) * 8 : (row * columns + col + 1) * 8], "little", signed=True
                )
                for col in range(columns)
            ]
            result.extend(min(words).to_bytes(8, "little", signed=True))
        return bytes(result)
    if node.op == "i64_cumsum":
        attrs = dict(node.attrs)
        if (
            len(operands) != 1
            or len(payloads) != 1
            or node.type.shape != operands[0].type.shape
            or node.type.dtype != "i64"
            or node.type.numerical_policy != "signed-i64"
            or operands[0].type.dtype not in {"i1", "i64"}
            or operands[0].type.numerical_policy != ("boolean" if operands[0].type.dtype == "i1" else "signed-i64")
            or len(node.type.shape) != 2
            or node.index_maps
            or set(attrs) != {"axis", "minimum_index_bits", "numeric_semantics"}
            or attrs["axis"] != 1
            or attrs["numeric_semantics"] != "signed-i64-prefix-sum-wrap-v1"
            or type(attrs["minimum_index_bits"]) is not int
            or not 1 <= attrs["minimum_index_bits"] <= 64
            or node.type.shape[1] >= 1 << attrs["minimum_index_bits"]
            or len(payloads[0]) != prod(node.type.shape) * (1 if operands[0].type.dtype == "i1" else 8)
        ):
            raise ValueError("constant i64 cumsum has different axis, geometry or arithmetic policy")
        rows, columns = node.type.shape
        width = 1 if operands[0].type.dtype == "i1" else 8
        result = bytearray()
        for row in range(rows):
            value = 0
            for column in range(columns):
                offset = (row * columns + column) * width
                value = (value + int.from_bytes(payloads[0][offset : offset + width], "little")) & ((1 << 64) - 1)
                result.extend(value.to_bytes(8, "little"))
        return bytes(result)
    if node.op == "i64_reduce_add":
        attrs = dict(node.attrs)
        if (
            len(operands) != 2
            or len(payloads) != 2
            or set(attrs) != {"axis", "minimum_index_bits", "numeric_semantics"}
            or attrs["axis"] != 1
            or attrs["numeric_semantics"] != "i64-add-modulo-2pow64-v1"
            or type(attrs["minimum_index_bits"]) is not int
            or not 1 <= attrs["minimum_index_bits"] <= 64
            or len(operands[0].type.shape) != 2
            or operands[0].type.shape[0] < 1
            or operands[0].type.shape[1] < 1
            or operands[0].type.shape[1] >= 1 << attrs["minimum_index_bits"]
            or operands[0].type != TensorType(operands[0].type.shape, "i64", "signed-i64")
            or node.type != TensorType((operands[0].type.shape[0],), "i64", "signed-i64")
            or operands[1].type != node.type
            or node.index_maps
            != (
                IndexMap(2, ((1, 0), (0, 1)), (0, 0)),
                IndexMap(2, ((1, 0),), (0,)),
                IndexMap(2, ((1, 0),), (0,)),
            )
        ):
            raise ValueError("constant i64 reduction has different axis, geometry or arithmetic policy")
        rows, columns = operands[0].type.shape
        if len(payloads[0]) != rows * columns * 8 or len(payloads[1]) != rows * 8:
            raise ValueError("constant i64 reduction has invalid byte length")
        result = bytearray()
        for row in range(rows):
            value = int.from_bytes(payloads[1][row * 8 : (row + 1) * 8], "little")
            for column in range(columns):
                offset = (row * columns + column) * 8
                value = (value + int.from_bytes(payloads[0][offset : offset + 8], "little")) & ((1 << 64) - 1)
            result.extend(value.to_bytes(8, "little"))
        return bytes(result)
    if node.op == "concat":
        axis = dict(node.attrs).get("axis")
        shape = node.type.shape
        if (
            len(operands) < 2
            or len(operands) != len(payloads)
            or node.index_maps
            or set(dict(node.attrs)) != {"axis"}
            or type(axis) is not int
            or not 0 <= axis < len(shape)
            or any(
                len(source.type.shape) != len(shape)
                or (source.type.dtype, source.type.numerical_policy) != (node.type.dtype, node.type.numerical_policy)
                or any(source.type.shape[d] != shape[d] for d in range(len(shape)) if d != axis)
                for source in operands
            )
            or sum(source.type.shape[axis] for source in operands) != shape[axis]
        ):
            raise ValueError("constant concat has a different axis, shape, type or layout")
        width = len(payloads[0]) // prod(operands[0].type.shape)
        if not width or any(
            len(data) != prod(source.type.shape) * width for source, data in zip(operands, payloads, strict=True)
        ):
            raise ValueError("constant concat has an invalid element width")
        outer = prod(shape[:axis])
        suffix = prod(shape[axis + 1 :])
        result = bytearray()
        for row in range(outer):
            for source, data in zip(operands, payloads, strict=True):
                stride = source.type.shape[axis] * suffix * width
                result.extend(data[row * stride : (row + 1) * stride])
        return bytes(result)
    if len(operands) != 1 or len(payloads) != 1:
        raise ValueError("constant tensor operation needs one operand")
    source, data = operands[0], payloads[0]
    if (source.type.dtype, source.type.numerical_policy) != (node.type.dtype, node.type.numerical_policy):
        raise ValueError("constant tensor movement cannot change dtype or numerical policy")
    if node.op in {"identity", "reshape"}:
        if (
            node.attrs
            or node.index_maps
            or prod(source.type.shape) != prod(node.type.shape)
            or node.op == "identity"
            and source.type != node.type
        ):
            raise ValueError("constant identity or reshape has different attributes, maps or shape")
        return data
    if node.op == "ordered_f32_scan_f64":
        if source.type != node.type:
            raise ValueError("constant scan source type differs from its output")
        return _scan(node, data)
    if node.op != "gather" or node.attrs or len(node.index_maps) != 2 or not node.type.shape:
        raise ValueError("constant gather needs one checked affine read and an identity output map")
    read, write = node.index_maps
    rank = len(node.type.shape)
    if read.loop_rank != rank or write != pointwise_identity_maps(rank, 1)[1]:
        raise ValueError("constant gather has a different loop domain or output map")
    width = len(data) // prod(source.type.shape)
    if not width or width * prod(source.type.shape) != len(data):
        raise ValueError("constant gather has an invalid element width")
    result = bytearray()
    for coordinate in product(*(range(extent) for extent in node.type.shape)):
        indices = read.apply(coordinate)
        if len(indices) != len(source.type.shape) or any(
            not 0 <= index < extent for index, extent in zip(indices, source.type.shape, strict=True)
        ):
            raise ValueError("constant gather reads outside its source")
        flat = 0
        for index, extent in zip(indices, source.type.shape, strict=True):
            flat = flat * extent + index
        result.extend(data[flat * width : (flat + 1) * width])
    return bytes(result)


def _scan(node, data):
    # The independent semantic evaluator uses a separate implementation.
    from .constant_folding import _binary, _cast_bits

    attributes = dict(node.attrs)
    stride, extent = attributes.get("stride"), attributes.get("extent")
    if (
        len(node.type.shape) != 1
        or node.type != TensorType(node.type.shape, "f32", "raw-bit-pattern")
        or node.index_maps
        or set(attributes) != {"stride", "extent", "numeric_semantics"}
        or attributes["numeric_semantics"] != "ordered-f32-prefix-f64-rne-v1"
        or type(stride) is not int
        or type(extent) is not int
        or stride <= 0
        or extent <= 0
        or node.type.shape[0] >= 1 << 63
        or node.type.shape[0] % (stride * extent)
        or len(data) != node.type.shape[0] * 4
    ):
        raise ValueError("constant scan has a different numerical policy, layout or lane geometry")
    accumulators, output = {}, bytearray()
    for position in range(node.type.shape[0]):
        lane = position % stride
        first = (position // stride) % extent == 0
        bits = int.from_bytes(data[position * 4 : (position + 1) * 4], "little")
        wide = _cast_bits(bits, "f32", "f64")
        summed = _binary(0 if first else accumulators[lane], wide, "f64", "add")
        accumulators[lane] = summed
        output.extend(_cast_bits(summed, "f64", "f32").to_bytes(4, "little"))
    return bytes(output)
