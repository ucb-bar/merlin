"""Recover convolutions and maximum pools from the window indexing of a program's tensor operations."""

from dataclasses import asdict, dataclass
from math import prod

from xdsl.dialects import arith, tensor
from xdsl.dialects.builtin import IntegerAttr
from xdsl.dialects.linalg.ops import GenericOp, TransposeOp
from xdsl.ir import SSAValue
from xdsl.ir.affine import AffineBinaryOpExpr, AffineBinaryOpKind, AffineDimExpr, AffineExpr, AffineMap, AffineSymExpr

from merlin.compiler.discovery.padded_dot import has_raw_readout
from merlin.compiler.frontend import ir
from merlin.compiler.semantic.convolution import Window2D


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
    expand = value.owner
    if not isinstance(expand, tensor.ExpandShapeOp) or expand.dynamic_output_shape:
        return None
    collapse = expand.src.owner
    if (isinstance(collapse, tensor.CollapseShapeOp) and len(_shape(expand.src)) == 1
            and prod(_shape(collapse.src)) == prod(_shape(value))):
        return collapse.src
    return None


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
    return _packed_windows(lhs, rhs, shape) or _affine_windows(lhs, rhs, shape)


def direct_regions(design, ops, regions):
    """Offer a direct window and any exact bias and narrow exit it can cover."""
    from merlin.compiler.discovery.convolution_epilogue import epilogue
    from merlin.contracts.numerics.readout import SCALED

    position = {op: i for i, op in enumerate(ops)}
    storage = {}
    for region in regions:
        if "direct_convolution" in region["parameters"]:
            continue  # a captured convolution is already whole
        # Reuse each proven cut of a packed dot, including the INT32 exit
        # after bias and a scaled exit without bias. These cuts operate on
        # filter columns, so they cannot move across a transposed output.
        keys = region["parameters"].keys()
        raw = len(region["ops"]) == 1 and not keys
        if not raw and not (keys & {"scale", "bias_argument"} and
                            keys <= {"bias_argument", "preload", "scale", "relu"}):
            continue
        root = ops[region["ops"][0]]
        if (conv := match(*root.inputs, root.results[0])) and (raw or not conv.transpose_output):
            mapping = region["mapping"]
            if mapping not in storage:
                storage[mapping] = has_raw_readout(design, mapping) and design.tile_storage(mapping)["fits"]
            if not storage[mapping]:
                continue
            geometry = {**asdict(conv.window), "filters": conv.filters}
            parameters = {"direct_convolution": geometry}
            yield {**region, "parameters": {**region["parameters"], **parameters}}
            if not raw:
                continue
            bindings = design.software["readout_bindings"][mapping]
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


def _coefficients(affine, term, spatial, tap):
    """The stride and dilation of one window coordinate, or None if it has another form."""
    if (not term.is_pure_affine() or any(
            (isinstance(node, AffineDimExpr) and not 0 <= node.position < affine.num_dims)
            or isinstance(node, AffineSymExpr)
            or isinstance(node, AffineBinaryOpExpr) and node.kind not in (
                AffineBinaryOpKind.Add, AffineBinaryOpKind.Mul)
            for node in term.dfs())):
        return None
    # Normalize both sides so commuted or distributed affine terms have
    # the same identity. Samples only recover coefficients, never prove
    # the indexing relation.
    term = term.simplify(affine.num_dims, affine.num_symbols)
    step, dilation = (term.eval(dims, ()) for dims in (
        tuple(int(i == part.position) for i in range(affine.num_dims)) for part in (spatial, tap)))
    expected = (spatial * step + tap * dilation).simplify(affine.num_dims, affine.num_symbols)
    return (step, dilation) if min(step, dilation) >= 1 and term == expected else None


def max_pool(op, lowest):
    """The NCHW tensor and window of a signed maximum, when no value besides the tensor's can win.

    Padding and the initial value must be ``lowest`` or less, and every window must hold an element of the tensor.
    """
    def background(value):
        literal = value.owner.input.owner if isinstance(value.owner, tensor.SplatOp) else None
        return (isinstance(literal, arith.ConstantOp) and isinstance(literal.value, IntegerAttr)
                and literal.value.value.data <= lowest)

    b, c, y, x, ky, kx = (AffineExpr.dimension(i) for i in range(6))
    if (not isinstance(op, GenericOp) or len(op.inputs) != 2 or len(op.outputs) != 1 or len(op.results) != 1
            or [it.data.value for it in op.iterator_types] != ["parallel"] * 4 + ["reduction"] * 2):
        return None
    affine, *others = (attr.data for attr in op.indexing_maps)
    body = op.body.block
    if (others != [AffineMap(6, 0, (ky, kx)), AffineMap(6, 0, (b, c, y, x))]
            or len(affine.results) != 4 or affine.results[:2] != (b, c)
            or len(body.ops) != 2 or not isinstance(body.first_op, arith.MaxSIOp)
            or set(body.first_op.operands) != {body.args[0], body.args[2]}
            or list(body.last_op.operands) != list(body.first_op.results)
            or not background(op.outputs[0]) or (padded := _remove_padding(op.inputs[0], background)) is None):
        return None
    source, padding = padded
    axes = _coefficients(affine, affine.results[2], y, ky), _coefficients(affine, affine.results[3], x, kx)
    if None in axes:
        return None
    batch, channels, height, width = _shape(source)
    kernel, (stride, dilation) = _shape(op.inputs[1]), zip(*axes)
    try:
        window = Window2D((batch, height, width, channels), kernel, stride, dilation, padding)
    except ValueError:
        return None
    if (dilation != (1, 1) or any(pad >= size for pad, size in zip(padding, kernel * 2))
            or (batch, channels, *window.output_spatial) != _shape(op.results[0])):
        return None
    return source, window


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
    gather = patches.owner
    if (not isinstance(gather, GenericOp) or len(gather.inputs) != 1
            or len(gather.outputs) != 1 or len(gather.results) != 1
            or [it.data.value for it in gather.iterator_types] != ["parallel"] * 6
            or gather.indexing_maps.data[-1].data != AffineMap.identity(6)
            or len(gather.body.block.ops) != 1 or gather.body.block.last_op.name != "linalg.yield"
            or list(gather.body.block.last_op.operands) != [gather.body.block.args[0]]):
        return None
    b, c, ky, kx, y, x = (AffineExpr.dimension(i) for i in (3, 0, 1, 2, 4, 5))
    affine = gather.indexing_maps.data[0].data
    if (affine.num_dims, affine.num_symbols, affine.results[:2]) != (6, 0, (b, c)) or len(affine.results) != 4:
        return None

    steps = _coefficients(affine, affine.results[2], y, ky), _coefficients(affine, affine.results[3], x, kx)
    weight = reshape_source(lhs, (filters, channels, kh, kw))
    if None in steps or weight is None:
        return None
    return _bind(gather.inputs[0], weight, steps, (batch, filters, oh, ow), transpose_output=True)


def _bind(activation, weight, steps, output, *, transpose_output):
    """Bind an NCHW window and FCHW weights to the tensors they view."""
    (sh, dh), (sw, dw) = steps
    batch, filters, *spatial = output
    if len(_shape(activation)) != 4 or (padded := _remove_padding(activation)) is None:
        return None
    activation, padding = padded
    n, ci, height, width = _shape(activation)
    f, channels, kh, kw = _shape(weight)
    if (n, ci, f) != (batch, channels, filters):
        return None
    image = transpose_source(activation, (0, 3, 1, 2))
    hwio = transpose_source(weight, (3, 2, 0, 1))
    if hwio is not None:
        flat = reshape_source(hwio, (ci * kh * kw, filters))
        if flat is not None:
            hwio = flat
    try:
        window = Window2D((batch, height, width, ci), (kh, kw), (sh, sw), (dh, dw), padding)
    except ValueError:
        return None
    if window.output_spatial != tuple(spatial):
        return None
    return Convolution(window, image if image is not None else activation, hwio if hwio is not None else weight,
                       (0, 2, 3, 1) if image is None else None, (2, 3, 1, 0) if hwio is None else None,
                       filters, transpose_output)


def channels_last(value):
    """The views, read by nothing else, that lay an NCHW result out as NHWC, or on to positions by filters."""
    views = []
    for name in ("linalg.transpose", "tensor.collapse_shape", "tensor.expand_shape"):
        uses = list(value.uses)
        if len(uses) != 1 or uses[0].operation.name != name or uses[0].operation.parent is not value.owner.parent:
            break
        views.append(uses[0].operation)
        value = views[-1].results[0]
    if not views or transpose_source(views[0].results[0], (0, 2, 3, 1)) is None:
        return []
    *positions, filters = _shape(views[0].results[0])
    return views if len(views) == 3 and _shape(value) == (prod(positions), filters) else views[:1]


def whole_window(op):
    """Read a captured convolution: one signed reduction over NCHW windows and FCHW weights."""
    if len(op.iterator_types) != 7 or not ir.integer_contraction(op):
        return None
    d = [AffineExpr.dimension(i) for i in range(7)]
    image = op.indexing_maps.data[0].data
    if len(image.results) != 4 or image.results[:2] != (d[0], d[4]):
        return None
    steps = [_coefficients(image, term, *dims) for term, dims in zip(image.results[2:], ((d[2], d[5]), (d[3], d[6])))]
    return None if None in steps else _bind(*op.inputs, steps, _shape(op.results[0]), transpose_output=False)


def _remove_padding(value, background=ir.is_zero_splat):
    """Peel a padded NCHW view without changing its original tensor."""
    pad = value.owner
    if not isinstance(pad, tensor.InsertSliceOp):
        return value, (0, 0, 0, 0)
    offsets = tuple(pad.static_offsets.get_values())
    if (not background(pad.dest) or any((pad.offsets, pad.sizes, pad.strides))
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
    """Recognize concat of flattened NHWC windows times flattened OHWI or HWIO weights."""
    positions, filters = shape
    flattened = transpose_source(rhs, (1, 0))
    weights = _flattened_source(rhs if flattened is None else flattened)
    if weights is None or len(_shape(weights)) != 4:
        return None
    weight_axes = None if flattened is None else (1, 2, 3, 0)
    kh, kw, ci, f = (_shape(weights)[axis] for axis in weight_axes or range(4))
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
    return Convolution(window, image, weights, (0, 2, 3, 1), weight_axes, filters, False)
