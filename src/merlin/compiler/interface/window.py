"""Schema for the signed convolution carried inside a device dispatch."""

from math import prod

from xdsl.dialects.builtin import DenseArrayBase, StringAttr, TensorType, i64

from merlin.compiler.discovery.convolution_window import Convolution
from merlin.compiler.semantic.convolution import Window2D


def attributes(convolution: Convolution):
    window = convolution.window
    layouts = {
        name: permutation for name, permutation in (
            ("image_permutation", convolution.image_permutation),
            ("weight_permutation", convolution.weight_permutation),
        ) if permutation is not None
    }
    return {
        key: DenseArrayBase.from_list(i64, values) for key, values in {
            "kernel": window.kernel, "stride": window.stride, "dilation": window.dilation,
            "padding": window.padding, **layouts,
        }.items()
    } | {"output_layout": StringAttr("filters_positions" if convolution.transpose_output else "positions_filters")}


def decode(op, operands=None) -> Convolution:
    """Check the serialized geometry and layouts and bind them to the image and weights."""
    if len(op.operands) not in (2, 3) or len(op.results) != 1 or op.regions or op.successors:
        raise ValueError("conv2d takes an image, weights and optional bias and returns one accumulator")
    return decode_geometry(op.attributes, op.operands if operands is None else operands, op.results[0].type)


def decode_geometry(attrs, operands, result_type) -> Convolution:
    image, weights, *bias = operands
    for typ, element in ((image.type, "i8"), (weights.type, "i8"), (result_type, "i32")):
        if not isinstance(typ, TensorType) or str(typ.element_type) != element:
            raise ValueError(f"conv2d requires ranked {element} tensors")

    def read(key, optional=False):
        attr = attrs.get(key)
        if optional and attr is None:
            return None
        if not isinstance(attr, DenseArrayBase) or attr.elt_type != i64:
            raise ValueError(f"conv2d requires i64 geometry for {key}")
        return tuple(attr.get_values())

    def shape(value, permutation):
        dims = value.type.get_shape()
        if permutation is None:
            return dims
        if sorted(permutation) != list(range(len(dims))):
            raise ValueError("conv2d operand layout must permute its axes")
        return tuple(dims[axis] for axis in permutation)

    image_axes, weight_axes = read("image_permutation", optional=True), read("weight_permutation", optional=True)
    window = Window2D(shape(image, image_axes), read("kernel"), read("stride"), read("dilation"), read("padding"))
    weight = shape(weights, weight_axes)
    reduction = (*window.kernel, window.input_shape[-1])
    if (len(weight) not in (2, 4) or weight[-1] <= 0
            or weight[:-1] != ((prod(reduction),) if len(weight) == 2 else reduction)):
        raise ValueError("conv2d weights must match the kernel and input channels in HWIO order")
    filters = weight[-1]
    if bias and (not isinstance(bias[0].type, TensorType) or str(bias[0].type.element_type) != "i32"
                 or bias[0].type.get_shape() != (filters,)):
        raise ValueError("conv2d bias is i32, one value per filter")
    layout = attrs.get("output_layout")
    if not isinstance(layout, StringAttr) or layout.data not in ("positions_filters", "filters_positions"):
        raise ValueError("conv2d requires an explicit result layout")
    transposed = layout.data == "filters_positions"
    positions = window.input_shape[0] * prod(window.output_spatial)
    if filters * positions >= 2**63 or result_type.get_shape() != (
        (filters, positions) if transposed else (positions, filters)
    ):
        raise ValueError("conv2d result shape does not match its geometry and layout")
    return Convolution(window, image, weights, image_axes, weight_axes, filters, transposed)
