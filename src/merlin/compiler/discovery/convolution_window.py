"""Recover a direct convolution over the verified window indexing of a packed dot."""

from dataclasses import asdict, dataclass
from math import prod

from xdsl.dialects import tensor
from xdsl.dialects.linalg.ops import GenericOp, TransposeOp
from xdsl.ir import SSAValue
from xdsl.ir.affine import AffineBinaryOpExpr, AffineBinaryOpKind, AffineDimExpr, AffineExpr, AffineMap, AffineSymExpr

from merlin.compiler.discovery.padded_dot import has_raw_readout
from merlin.compiler.frontend import ir
from merlin.compiler.semantic.convolution import Window2D
from merlin.contracts.isa.mappings import readouts


@dataclass(frozen=True)
class Convolution:
    window: Window2D
    image: SSAValue
    weights: SSAValue
    image_permutation: tuple[int, ...] | None
    weight_permutation: tuple[int, ...] | None
    filters: int
    transpose_output: bool

    def fits_index_width(self, bits):
        return fits_index_width(self.window, self.filters, bits)


def fits_index_width(window, filters, bits):
    """Check the linear offsets and coordinates used by counted window schedules."""
    oh, ow = window.output_spatial
    kh, kw = window.kernel
    sh, sw = window.stride
    dh, dw = window.dilation
    batch, _, width, channels = window.input_shape
    top, left, _, _ = window.padding
    return max(prod(window.input_shape), batch * oh * ow * filters, channels * kh * kw * filters,
               oh * sh + kh * dh + top, ow * sw + kw * dw + left, width + left + sw,
               sw * channels) < 1 << (bits - 1)


def _shape(value):
    return value.type.get_shape()


def _flattened_source(value):
    """The tensor before a static row-major reshape."""
    if isinstance(value.owner, tensor.CollapseShapeOp):
        return value.owner.src
    expand = value.owner
    if not isinstance(expand, tensor.ExpandShapeOp) or expand.dynamic_output_shape:
        return None
    collapse = expand.src.owner
    if (isinstance(collapse, tensor.CollapseShapeOp) and len(_shape(expand.src)) == 1
            and prod(_shape(collapse.src)) == prod(_shape(value))):
        return collapse.src
    return expand.src


def reshape_source(value, shape):
    """Recognize a static row-major reshape of a value with the given shape."""
    source = _flattened_source(value)
    return source if source is not None and _shape(source) == shape else None


def transpose_source(value, permutation):
    """Recognize an exact element permutation with no change to scalar values."""
    op = value.owner
    if isinstance(op, TransposeOp) and tuple(op.permutation.get_values()) == permutation:
        source, = op.inputs
        if len(op.body.block.ops) == 1 and list(op.body.block.last_op.operands) == list(op.body.block.args[:1]):
            return source
    return None


def match(lhs, rhs, result):
    """Infer geometry from affine maps and checked views, independent of provenance."""
    shape = _shape(result)
    if len(shape) != 2 or any(ir.element_type(v.type) != "i8" for v in (lhs, rhs)):
        return None
    return _packed_windows(lhs, rhs, shape) or _affine_windows(lhs, rhs, shape) or _row_windows(lhs, rhs, shape)


def direct_regions(design, ops, regions):
    """Offer a direct window and any exact bias and narrow exit it can cover."""
    from merlin.compiler.discovery.convolution_epilogue import epilogue
    from merlin.contracts.numerics.readout import SCALED

    position = {op: i for i, op in enumerate(ops)}
    storage = {}
    for region in regions:
        if len(region["ops"]) != 1 or region["parameters"]:
            continue
        root = ops[region["ops"][0]]
        if conv := match(*root.inputs, root.results[0]):
            mapping = region["mapping"]
            if mapping not in storage:
                storage[mapping] = has_raw_readout(design, mapping) and design.tile_storage(mapping)["fits"]
            if not storage[mapping]:
                continue
            geometry = {**asdict(conv.window), "filters": conv.filters}
            parameters = {"direct_convolution": geometry}
            yield {**region, "parameters": parameters}
            bindings = readouts(design, mapping)
            preload = next((entry["bias_preload"] for entry in bindings.values() if "bias_preload" in entry), None)
            if preload is None or (fused := epilogue(conv, root.results[0])) is None:
                continue
            for exit_name, binding in bindings.items():
                readout = design.numerics["readouts"][exit_name]
                output = design.numerics["formats"][readout["output"]]
                if readout["steps"] != SCALED or (output["kind"], output["bits"]) != ("signed_integer", 8):
                    continue
                members = [region["ops"][0], *(position[op] for op in fused.members)]
                original = sorted({attr.data for i in members for attr in ops[i].attributes.get("prov.original_sites", ())})
                yield {**region, "ops": members, "exit": exit_name, "fields": binding,
                       "original_sites": original,
                       "derivation": {**region["derivation"], "readout": "gain_one_matches_signed_saturation",
                                      "bias": "modular_i32_per_filter"},
                       "parameters": {**parameters, "bias_argument": fused.bias.index, "preload": preload,
                                      "scale": 1.0}}


def _gathered(value):
    """The tensor and the index map of a loop that only copies numbers, or None."""
    loop = value.owner
    if (not isinstance(loop, GenericOp) or len(loop.inputs) != 1 or len(loop.outputs) != 1 or len(loop.results) != 1
            or {it.data.value for it in loop.iterator_types} != {"parallel"}
            or loop.indexing_maps.data[-1].data != AffineMap.identity(len(_shape(value)))
            or len(loop.body.block.ops) != 1 or loop.body.block.last_op.name != "linalg.yield"
            or list(loop.body.block.last_op.operands) != [loop.body.block.args[0]]):
        return None
    return loop.inputs[0], loop.indexing_maps.data[0].data


def _steps(affine, axis, spatial, tap):
    """Stride and dilation of an axis with the index ``spatial * stride + tap * dilation``. A loop with one step may be None.

    Both sides are simplified, so that the order of the terms does not matter. Samples only recover the numbers and never prove
    the relation."""
    term, loops = affine.results[axis], affine.num_dims
    if (not term.is_pure_affine() or any(
            (isinstance(node, AffineDimExpr) and not 0 <= node.position < loops)
            or isinstance(node, AffineSymExpr)
            or isinstance(node, AffineBinaryOpExpr) and node.kind not in (AffineBinaryOpKind.Add, AffineBinaryOpKind.Mul)
            for node in term.dfs())):
        return None
    term, expected, found = term.simplify(loops, affine.num_symbols), AffineExpr.constant(0), []
    for loop in (spatial, tap):
        step = 1 if loop is None else term.eval(tuple(int(i == loop) for i in range(loops)), ())
        expected = expected if loop is None else expected + AffineExpr.dimension(loop) * step
        found.append(step)
    return tuple(found) if min(found) >= 1 and term == expected.simplify(loops, affine.num_symbols) else None


def _affine_windows(lhs, rhs, shape):
    filters, positions = shape
    owner = rhs.owner
    if not isinstance(owner, tensor.ExpandShapeOp) or not isinstance(owner.src.owner, tensor.CollapseShapeOp):
        return None
    patches = owner.src.owner.src
    if len(_shape(patches)) != 6 or patches is not reshape_source(rhs, _shape(patches)):
        return None
    channels, kh, kw, batch, oh, ow = _shape(patches)
    if (min(channels, kh, kw, batch, oh, ow, filters) <= 0
            or _shape(rhs) != (channels * kh * kw, positions) or positions != batch * oh * ow):
        return None
    if (gathered := _gathered(patches)) is None:
        return None
    activation, affine = gathered
    b, c, ky, kx, y, x = (AffineExpr.dimension(i) for i in (3, 0, 1, 2, 4, 5))
    if (affine.num_dims, affine.num_symbols, affine.results[:2]) != (6, 0, (b, c)) or len(affine.results) != 4:
        return None

    vertical, horizontal = _steps(affine, 2, 4, 1), _steps(affine, 3, 5, 2)
    if vertical is None or horizontal is None:
        return None
    sh, dh = vertical
    sw, dw = horizontal
    if len(_shape(activation)) != 4:
        return None
    pn, pc, _, _ = _shape(activation)
    padded = _remove_padding(activation)
    if padded is None:
        return None
    activation, padding = padded
    n, ci, height, width = _shape(activation)
    if (n, ci) != (pn, pc) or (n, ci) != (batch, channels):
        return None
    image = transpose_source(activation, (0, 3, 1, 2))
    if image is not None and _shape(image) != (n, height, width, ci):
        return None
    weight = reshape_source(lhs, (filters, ci, kh, kw))
    if weight is None:
        return None
    hwio = transpose_source(weight, (3, 2, 0, 1))
    if hwio is not None:
        flat = reshape_source(hwio, (ci * kh * kw, filters))
        if flat is not None:
            hwio = flat
    try:
        window = Window2D((batch, height, width, ci), (kh, kw), (sh, sw), (dh, dw), padding)
    except ValueError:
        return None
    if window.output_spatial != (oh, ow):
        return None
    return Convolution(window, image if image is not None else activation, hwio if hwio is not None else weight,
                       (0, 2, 3, 1) if image is None else None, (2, 3, 1, 0) if hwio is None else None,
                       filters, True)


def _row_windows(lhs, rhs, shape):
    """Recognize one row of ``lhs`` for each pixel of the result, which is how Merlin writes a convolution that a program keeps
    whole. Loops with one step are left out there."""
    positions, filters = shape
    patches = lhs if isinstance(lhs.owner, GenericOp) else _flattened_source(lhs)
    if patches is None or (gathered := _gathered(patches)) is None:
        return None
    (activation, affine), sizes = gathered, _shape(patches)
    split = next((axis for axis in range(len(sizes) + 1) if prod(sizes[:axis]) == positions), None)
    if split is None or affine.num_symbols or len(affine.results) != 4 or (padded := _remove_padding(activation)) is None:
        return None
    image, padding = padded
    used = [sorted({node.position for node in term.dfs() if isinstance(node, AffineDimExpr)}) for term in affine.results]
    pixel = [[loop for loop in loops if loop < split] for loops in used]
    tap = [[loop for loop in loops if loop >= split] for loops in used]
    if [loop for loops in (*pixel, *tap) for loop in loops] != list(range(len(sizes))) or max(map(len, (*pixel, *tap))) > 1:
        return None
    steps = [_steps(affine, axis, *(loops[0] if loops else None for loops in (pixel[axis], tap[axis]))) for axis in range(4)]
    batch, one, oh, ow = (prod(sizes[loop] for loop in loops) for loops in pixel)
    only, channels, kh, kw = (prod(sizes[loop] for loop in loops) for loops in tap)
    n, c, height, width = _shape(image)
    weight, order = _weights(rhs, filters, (channels, kh, kw))
    if None in steps or steps[:2] != [(1, 1)] * 2 or (one, only) != (1, 1) or (n, c) != (batch, channels) or weight is None:
        return None
    try:
        window = Window2D((batch, height, width, channels), (kh, kw), *zip(*steps[2:], strict=True), padding)
    except ValueError:
        return None
    if window.output_spatial != (oh, ow):
        return None
    return Convolution(window, image, weight, (0, 2, 3, 1), order, filters, False)


def _weights(value, filters, tap):
    """The weights behind a matrix with a column for each filter, and the permutation to HWIO. ``tap`` has channels, height and width.
    Weights that the program stores are already turned."""
    if (stored := reshape_source(value, (*tap, filters))) is not None and not isinstance(stored.owner, TransposeOp):
        return stored, (1, 2, 0, 3)
    for turned in (value, _flattened_source(value)):
        if filters > 1 and turned is not None and isinstance(turned.owner, TransposeOp) and _shape(turned)[-1] == filters:
            if (source := transpose_source(turned, (*range(1, len(_shape(turned))), 0))) is not None:
                source = source if _shape(source) == (filters, *tap) else reshape_source(source, (filters, *tap))
                return source, (2, 3, 1, 0)
    return (reshape_source(value, (1, *tap)) if filters == 1 else None), (2, 3, 1, 0)


def _remove_padding(value):
    """Peel a zero-padded NCHW view without changing its original tensor."""
    pad = value.owner
    if not isinstance(pad, tensor.InsertSliceOp):
        return value, (0, 0, 0, 0)
    offsets = tuple(pad.static_offsets.get_values())
    if (not ir.is_zero_splat(pad.dest) or any((pad.offsets, pad.sizes, pad.strides))
            or len(offsets) != 4 or offsets[:2] != (0, 0)
            or tuple(pad.static_strides.get_values()) != (1, 1, 1, 1)
            or tuple(pad.static_sizes.get_values()) != _shape(pad.source)
            or _shape(pad.dest)[:2] != _shape(pad.source)[:2]):
        return None
    top, left = offsets[2:]
    h, w = _shape(pad.source)[2:]
    ph, pw = _shape(value)[2:]
    return pad.source, (top, left, ph - top - h, pw - left - w)


def _window_slice(value):
    """Compose static NCHW spatial slices back to their common input."""
    starts, steps = (0, 0), (1, 1)
    while isinstance(op := value.owner, tensor.ExtractSliceOp):
        if any((op.offsets, op.sizes, op.strides)) or len(_shape(op.source)) != 4:
            return None
        offsets = tuple(op.static_offsets.get_values())
        sizes = tuple(op.static_sizes.get_values())
        strides = tuple(op.static_strides.get_values())
        if (len(_shape(value)) != 4 or sizes != _shape(value) or offsets[:2] != (0, 0)
                or sizes[:2] != _shape(op.source)[:2] or strides[:2] != (1, 1)):
            return None
        starts = tuple(offset + begin * stride for offset, begin, stride in zip(offsets[2:], starts, strides[2:]))
        steps = tuple(inner * outer for inner, outer in zip(steps, strides[2:]))
        value = op.source
    return value, starts, steps


def _packed_windows(packed, rhs, shape):
    """Recognize concat of flattened NHWC windows times flattened OHWI weights."""
    positions, filters = shape
    flattened = transpose_source(rhs, (1, 0))
    weights = _flattened_source(flattened) if flattened is not None else None
    if weights is None or len(_shape(weights)) != 4:
        return None
    f, kh, kw, ci = _shape(weights)
    if min(f, kh, kw, ci) <= 0 or f != filters or _shape(rhs) != (kh * kw * ci, f):
        return None
    concat = packed.owner
    pieces = tuple(concat.operands) if isinstance(concat, tensor.ConcatOp) and concat.dim.value.data == 1 else (packed,)
    if len(pieces) != kh * kw:
        return None
    slices = []
    for piece in pieces:
        nhwc = _flattened_source(piece)
        if nhwc is None or len(_shape(nhwc)) != 4 or _shape(piece) != (positions, ci):
            return None
        n, oh, ow, c = _shape(nhwc)
        if c != ci or positions != n * oh * ow:
            return None
        nchw = transpose_source(nhwc, (0, 2, 3, 1))
        slice_ = _window_slice(nchw) if nchw is not None else None
        if slice_ is None:
            return None
        slices.append((*slice_, (n, oh, ow, c)))
    image, start, strides, shape = slices[0]
    if start != (0, 0) or any(base is not image or steps != strides or dims != shape
                               for base, _, steps, dims in slices):
        return None
    dh = slices[kw][1][0] if kh > 1 else 1
    dw = slices[1][1][1] if kw > 1 else 1
    if any(start != (tap // kw * dh, tap % kw * dw) for tap, (_, start, _, _) in enumerate(slices)):
        return None
    padded = _remove_padding(image)
    if padded is None:
        return None
    image, padding = padded
    batch, channels, height, width = _shape(image)
    if (batch, channels) != (n, ci):
        return None
    try:
        window = Window2D((batch, height, width, ci), (kh, kw), strides, (dh, dw), padding)
    except ValueError:
        return None
    if window.output_spatial != (oh, ow):
        return None
    return Convolution(window, image, weights, (0, 2, 3, 1), (1, 2, 3, 0), filters, False)
