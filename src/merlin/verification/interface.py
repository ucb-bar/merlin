"""Semantics of ``merlin_iface`` dispatches for the reference interpreter.

Written from the dialect's definition (``docs/05-lower-a-program/README.md``), independently of the compiler
code that emits it: a dispatch runs its body on its operands; ``matmul`` is the exact
``i8 x i8`` sum in ``i32`` plus an optional per-column bias with two's-complement wrap;
``commit`` applies its epilogue in order (``relu`` in ``i32``; ``scale`` multiplies in
``f32``, rounds half to even, clamps to ``[-128, 127]`` and narrows to ``i8``).
"""

from __future__ import annotations

from typing import Any

import numpy as np

PREFIX = "merlin_iface."


def _wrap_i32(values: np.ndarray) -> np.ndarray:
    return values.astype(np.int64).astype(np.uint32).view(np.int32)


def matmul(lhs: np.ndarray, rhs: np.ndarray, bias: np.ndarray | None = None) -> np.ndarray:
    total = np.matmul(lhs.astype(np.int64), rhs.astype(np.int64))
    if bias is not None:
        total = total + bias.astype(np.int64)
    return np.ascontiguousarray(_wrap_i32(total))


def commit(accumulator: np.ndarray, epilogue: list[str], scale: float | None) -> np.ndarray:
    value = accumulator
    for step in epilogue:
        if step == "relu":
            value = np.maximum(value, np.int32(0))
        elif step == "scale":
            scaled = value.astype(np.float32) * np.float32(scale)
            value = np.clip(np.round(scaled), np.float32(-128), np.float32(127)).astype(np.int8)
        else:
            raise ValueError(f"unknown epilogue step {step!r}")
    return np.ascontiguousarray(value)


def _name(op: Any) -> str:
    return op.op_name.data if op.name == "builtin.unregistered" else op.name


def evaluate_dispatch(op: Any, env: dict[int, Any], observe=None, *, suppress_products=False) -> list[np.ndarray]:
    """The dispatch's results; ``observe(body_op, value)`` sees every commit."""
    block = op.regions[0].blocks[0]
    local = {id(arg): env[id(value)] for arg, value in zip(block.args, op.operands, strict=True)}
    if "body" in op.attributes:
        from collections import defaultdict

        from merlin.verification.reference import evaluate_op, last_uses

        release = defaultdict(list)
        for value, index in last_uses(block).items():
            release[index].append(value)
        for index, inner in enumerate(block.ops):
            if inner is block.last_op:
                break
            values = evaluate_op(inner, local)
            local.update((id(result), value) for result, value in zip(inner.results, values, strict=True))
            if observe is not None and values:
                observe(inner, values[0])
            for value in release[index]:
                local.pop(value, None)
        return [local[id(value)] for value in block.last_op.operands]
    for inner in block.ops:
        name = _name(inner)
        args = [local[id(v)] for v in inner.operands]
        if name == PREFIX + "yield":
            return args
        if suppress_products and name in (PREFIX + "matmul", PREFIX + "conv2d"):
            args[0] = np.zeros_like(args[0])
        if name == PREFIX + "matmul":
            result = matmul(*args)
        elif name == PREFIX + "conv2d":
            result = _conv2d(inner, *args)
        elif name == PREFIX + "commit":
            epilogue = [a.data for a in inner.attributes["epilogue"].data]
            scale = inner.attributes["scale"].value.data if "scale" in inner.attributes else None
            result = commit(args[0], epilogue, scale)
            if observe is not None:
                observe(inner, result)
        else:
            raise ValueError(f"{name} is not a merlin_iface body operation")
        local[id(inner.results[0])] = result
    raise ValueError("a dispatch body ends with merlin_iface.yield")


def _conv2d(op, image, weights, bias=None):
    """Evaluate the published convolution contract directly from arrays and attributes."""
    attrs = op.attributes

    def integers(name):
        return tuple(attrs[name].get_values())

    if "image_permutation" in attrs:
        image = image.transpose(integers("image_permutation"))
    if "weight_permutation" in attrs:
        weights = weights.transpose(integers("weight_permutation"))
    batch, height, width, channels = image.shape
    kh, kw = integers("kernel")
    sh, sw = integers("stride")
    dh, dw = integers("dilation")
    top, left, bottom, right = integers("padding")
    if min(kh, kw, sh, sw, dh, dw) < 1 or min(top, left, bottom, right) < 0:
        raise ValueError("invalid convolution geometry")
    oh = (height + top + bottom - dh * (kh - 1) - 1) // sh + 1
    ow = (width + left + right - dw * (kw - 1) - 1) // sw + 1
    filters = weights.shape[-1]
    if min(batch, channels, filters, oh, ow) < 1 or weights.shape[:-1] not in ((kh * kw * channels,), (kh, kw, channels)):
        raise ValueError("convolution arrays do not match the declared window")
    if image.dtype != np.int8 or weights.dtype != np.int8 or (
        bias is not None and (bias.dtype != np.int32 or bias.shape != (filters,))
    ):
        raise ValueError("convolution expects signed byte operands and optional i32 bias per filter")
    padded = np.pad(image, ((0, 0), (top, bottom), (left, right), (0, 0))).astype(np.int64)
    weights = weights.reshape(kh, kw, channels, filters).astype(np.int64)
    total = np.zeros((batch, oh, ow, filters), dtype=np.int64)
    for y in range(kh):
        for x in range(kw):
            iy, ix = y * dh, x * dw
            total += padded[:, iy:iy + oh * sh:sh, ix:ix + ow * sw:sw, :] @ weights[y, x]
    if bias is not None:
        total += bias
    result = _wrap_i32(total.reshape(-1, filters))
    layout = attrs["output_layout"].data
    if layout == "filters_positions":
        result = np.ascontiguousarray(result.T)
    elif layout != "positions_filters":
        raise ValueError("unknown convolution result layout")
    if result.shape != op.results[0].type.get_shape():
        raise ValueError("convolution result does not match the declared shape")
    return result


__all__ = ["commit", "evaluate_dispatch", "matmul"]
