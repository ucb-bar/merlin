"""Sampling geometry of imported floating CNNs that predate the ATen site inventory."""

import math

from xdsl.ir.affine import AffineExpr, AffineMap

from merlin.compiler.frontend import ir
from merlin.compiler.frontend.residuals import is_relu, is_residual_add

_RESHAPES = {"tensor.expand_shape", "tensor.collapse_shape"}
_D = tuple(map(AffineExpr.dimension, range(6)))


def _source_op(op):
    return getattr(getattr(op, "attributes", {}).get("prov.aten"), "data", None)


def _unshape(value):
    while getattr(value.owner, "name", None) in _RESHAPES:
        value = value.owner.operands[0]
    return value


def _padded(value, amount, fill):
    pad = value.owner
    if amount == 0:
        return value
    if getattr(pad, "name", None) != "tensor.insert_slice":
        return None
    source, dest = pad.source.type.get_shape(), value.type.get_shape()
    if (len(source) != 4 or source[:2] != dest[:2] or dest[2:] != tuple(s + 2 * amount for s in source[2:])
            or tuple(pad.static_offsets.get_values()) != (0, 0, amount, amount)
            or tuple(pad.static_sizes.get_values()) != source or tuple(pad.static_strides.get_values()) != (1,) * 4):
        return None
    splat = pad.dest.owner
    if getattr(splat, "name", None) != "tensor.splat":
        return None
    constant = splat.operands[0].owner
    if getattr(constant, "name", None) != "arith.constant" or getattr(constant.value.value, "data", None) != fill:
        return None
    return pad.source


def _convolution(op):
    if op.name != "linalg.matmul" or _source_op(op) != "aten.convolution.default":
        return None
    weight, columns = (_unshape(v) for v in op.operands[:2])
    gather = columns.owner
    if (len(weight.type.get_shape()) != 4 or getattr(gather, "name", None) != "linalg.generic"
            or len(gather.inputs) != 1 or len(columns.type.get_shape()) != 6):
        return None
    f, c, kh, kw = weight.type.get_shape()
    channels, rows, cols, batch, h, w = columns.type.get_shape()
    if ((c, kh, kw) != (channels, rows, cols) or kh != kw or kh < 1 or kh % 2 != 1 or batch != 1
            or [i.data.value for i in gather.iterator_types] != ["parallel"] * 6
            or tuple(gather.body.block.ops) != (gather.body.block.last_op,)
            or list(gather.body.block.last_op.operands) != [gather.body.block.args[0]]):
        return None
    access, output = (m.data for m in gather.indexing_maps)
    if access.num_dims != 6 or access.num_symbols or output != AffineMap.identity(6):
        return None
    step = access.eval((0, 0, 0, 0, 1, 0), ())[2]
    d = _D
    expected = AffineMap(6, 0, (d[3], d[0], d[4] * step + d[1], d[5] * step + d[2]))
    if (step < 1 or access != expected or op.operands[0].type.get_shape() != (f, c * kh * kw)
            or op.operands[1].type.get_shape() != (c * kh * kw, batch * h * w)):
        return None
    source = _padded(gather.inputs[0], kh // 2, 0)
    if source is None:
        return None
    n, cin, height, width = source.type.get_shape()
    if (n, cin) != (1, c) or ((height - 1) // step + 1, (width - 1) // step + 1) != (h, w):
        return None
    return (kh, step, c, f), source


def _pool(op):
    if (op.name == "linalg.reduce" and _source_op(op) == "aten.mean.dim"
            and tuple(op.dimensions.get_values()) == (2, 3)):
        if op.operands[0].type.get_shape()[:1] == (1,) and len(op.operands[0].type.get_shape()) == 4:
            size = math.prod(op.operands[0].type.get_shape()[2:])
            for use in op.results[0].uses:
                div = use.operation
                if (div.name == "linalg.generic" and div.inputs[0] is op.results[0] and len(div.inputs) == 2
                        and [b.name for b in div.body.block.ops] == ["arith.divf", "linalg.yield"]):
                    splat = div.inputs[1].owner
                    if getattr(splat, "name", None) == "tensor.splat":
                        const = splat.operands[0].owner
                        if getattr(const, "name", None) == "arith.constant" and const.value.value.data == size:
                            return "avg"
    if (_source_op(op) == "aten.max_pool2d_with_indices.default" and op.name == "linalg.generic"
            and len(op.inputs) == 2 and op.inputs[1].type.get_shape() == (3, 3)
            and len(op.results[0].type.get_shape()) == 4 and op.results[0].type.get_shape()[0] == 1
            and _padded(op.inputs[0], 1, -math.inf) is not None):
        n, c, h, w, y, x = _D
        maps = [AffineMap(6, 0, t) for t in [(n, c, h * 2 + y, w * 2 + x), (y, x), (n, c, h, w)]]
        if ([m.data for m in op.indexing_maps] == maps
                and [i.data.value for i in op.iterator_types] == ["parallel"] * 4 + ["reduction"] * 2):
            return "max"
    return None


def _linear(op):
    if op.name != "linalg.matmul" or _source_op(op) != "aten.addmm.default":
        return False
    for use in op.results[0].uses:
        add = use.operation
        if (add.name == "linalg.generic" and len(add.inputs) == 2 and add.inputs[0] is op.results[0]
                and add.inputs[1].type.get_shape() == (op.results[0].type.get_shape()[-1],)
                and [b.name for b in add.body.block.ops] == ["arith.addf", "linalg.yield"]):
            return True
    return False


def _activation_path(value, convs):
    """Follow the activation, stopping at the previous residual join or an unknown operation."""
    path = {}
    products = []
    while value not in path:
        path[value] = tuple(reversed(products))
        op = value.owner
        if op in convs:
            geometry, value = convs[op]
            products.append(geometry)
        elif (getattr(op, "name", None) in _RESHAPES | {"linalg.transpose"}
              or (getattr(op, "name", None) == "linalg.generic" and _source_op(op) in {
                  "aten._native_batch_norm_legit_no_training.default", "aten.relu.default"})):
            value = op.operands[0]
        else:
            break
    return path


def _branches(add, convs):
    if not is_residual_add(add) or not any(is_relu(u.operation) for u in add.results[0].uses):
        return None
    left, right = (_activation_path(v, convs) for v in add.operands[:2])
    for shared in left:
        if shared in right:
            branches = sorted((left[shared], right[shared]), key=len, reverse=True)
            if not branches[1] and shared not in add.operands[:2]:
                return None  # The shorter branch changes the shared tensor.
            return branches
    return None


def prepared_patterns(module, classify_branches):
    ops = list(ir.entry_function(module).body.block.ops)
    convs = {}
    for index, op in enumerate(ops):
        geometry = _convolution(op)
        if geometry:
            convs[op] = geometry
            yield "conv", geometry[0][:2], index
        elif kind := _pool(op):
            yield "pool", (kind,), index
        elif _linear(op):
            yield "fc", (), index
        elif _source_op(op) == "aten.add.Tensor" and (branches := _branches(op, convs)):
            for kind, pattern in classify_branches(*branches):
                yield kind, pattern, index
