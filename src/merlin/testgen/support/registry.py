"""Bounded registry search for functional binary tensor calls with a contraction signature."""

from __future__ import annotations

import warnings

import torch


def binary_schemas():
    from m2m.coverage import registry

    inventory = registry()
    selected = []
    for key in inventory:
        _, name, overload = key.split(".")
        op = getattr(getattr(torch.ops.aten, name), overload)
        schema = op._schema
        args = schema.arguments
        if (
            schema.is_mutable
            or len(schema.returns) != 1
            or str(schema.returns[0].type) != "Tensor"
            or len(args) < 2
            or any(a.kwarg_only or str(a.type) != "Tensor" for a in args[:2])
            or any(not a.has_default_value() for a in args[2:])
            or any(a.alias_info for a in [*args, *schema.returns])
        ):
            continue
        selected.append(op)
    return inventory, selected


def screen(operators, shape, batched, widened):
    """Run abstract kernels on storage-free tensors before considering numerical execution."""
    return matrix_schemas(
        operators, shape, batched, torch.int32 if widened else torch.int8, torch.int32,
    )


def matrix_schemas(operators, shape, batched, input_dtype, result_dtype):
    """Find functional schemas whose abstract result has the chosen matrix signature."""
    m, k, n = shape
    prefix = (2,) if batched else ()
    lhs, rhs = [
        torch.empty((*prefix, *dims), device="meta", dtype=input_dtype)
        for dims in ((m, k), (k, n))
    ]
    outcomes = {}
    matches = []
    with warnings.catch_warnings(), torch.no_grad():
        warnings.simplefilter("ignore")
        for op in operators:
            try:
                result = op(lhs, rhs)
            except (
                RuntimeError,
                NotImplementedError,
                ValueError,
                TypeError,
                IndexError,
                AssertionError,
            ) as error:
                outcomes[str(op)] = "meta_refused:" + type(error).__name__
                continue
            if (
                isinstance(result, torch.Tensor)
                and result.device.type == "meta"
                and result.layout == torch.strided
                and result.dtype == result_dtype
                and tuple(result.shape) == (*prefix, m, n)
            ):
                matches.append(op)
            else:
                outcomes[str(op)] = "other_result_signature"
    return matches, outcomes


def contraction_calls(inventory, shape):
    """Supply required parameters for functional contracts missed by binary call screening."""
    aten = torch.ops.aten
    m, k, n = shape
    batch = 3
    matrix = ((m, k), (k, n))
    signatures = {
        aten.addmm.default: (((m, n), *matrix), None),
        aten.baddbmm.default: (((batch, m, n), (batch, m, k), (batch, k, n)), None),
        aten.addbmm.default: (((m, n), (batch, m, k), (batch, k, n)), None),
        aten.addmv.default: (((m,), (m, k), (k,)), None),
        aten.mv.default: (((m, k), (k,)), None),
        aten.dot.default: (((k,), (k,)), None),
        aten.einsum.default: (matrix, lambda lhs, rhs: aten.einsum.default("mk,kn->mn", [lhs, rhs])),
        aten.linalg_multi_dot.default: (matrix, lambda lhs, rhs: aten.linalg_multi_dot.default([lhs, rhs])),
        aten.linear.default: (((m, k), (n, k), (n,)), None),
    }
    return {str(op): (shapes, WidenedCall(call or op))
            for op, (shapes, call) in signatures.items() if str(op) in inventory}


class WidenedCall(torch.nn.Module):
    def __init__(self, call):
        super().__init__()
        self.call = call

    def forward(self, *args):
        return self.call(*(arg.int() for arg in args))


class Witness(torch.nn.Module):
    """Compose a registry overload with the input conversions and exit being tested."""

    def __init__(self, op, widened, form, output_bounds):
        super().__init__()
        self.op = op
        self.widened = widened
        self.form = form
        self.lower, self.upper = output_bounds

    def product(self, lhs, rhs):
        if self.widened:
            lhs, rhs = lhs.int(), rhs.int()
        return self.op(lhs, rhs)

    def forward(self, lhs, rhs, *extra):
        raw = self.product(lhs, rhs)
        if self.form == "shared_rhs":
            return raw, self.product(extra[0], rhs)
        if self.form == "independent":
            return raw, self.product(extra[0], extra[1])
        if self.form == "shared_lhs":
            return raw, self.product(lhs, extra[0])
        if self.form == "raw":
            return raw
        if self.form == "bias":
            return raw + extra[0]
        acc = raw.relu() if self.form == "relu_scaled" else raw
        scaled = acc.float() * 0.5
        if self.form.startswith("readout."):
            for stage in self.form.split(".")[1:]:
                if stage == "round_even":
                    scaled = scaled.round()
                elif stage == "lower":
                    scaled = scaled.clamp(min=self.lower)
                elif stage == "upper":
                    scaled = scaled.clamp(max=self.upper)
                else:
                    raise ValueError(f"unknown readout operation {stage}")
            return scaled.to(torch.int8)
        rounded = scaled.floor() if self.form == "floor" else scaled.round()
        result = rounded.clamp(self.lower, self.upper).to(torch.int8)
        return (raw, result) if self.form == "live_raw" else result


def window_calls(inventory):
    """Schema matching proposes probes. Numerical and indexing checks establish support."""
    from .windows import WindowProduct

    common = ("input", "weight", "bias", "stride", "padding", "dilation")
    for key in inventory:
        _, name, overload = key.split(".")
        if name.startswith("_"):
            continue
        op = getattr(getattr(torch.ops.aten, name), overload)
        schema = op._schema
        args = schema.arguments
        if schema.is_mutable or tuple(a.name for a in args[:6]) != common:
            continue
        tail = tuple(a.name for a in args[6:])
        generic = tail == ("transposed", "output_padding", "groups")
        if not generic and tail != ("groups",):
            continue
        rank = args[3].N or 2
        same = str(args[4].type) == "str"
        if rank not in (1, 2, 3) or (generic and same):
            continue
        size = 9 if rank == 2 else 5
        window = WindowProduct((1, 3, *((size,) * rank)), (4, 3, *((3,) * rank)),
                               (2 if generic else 1,) * rank, (int(same or generic),) * rank, (1,) * rank)
        yield key, window, WindowCall(op, window, same, generic)


class WindowCall(torch.nn.Module):
    def __init__(self, op, window, same, generic):
        super().__init__()
        self.op = op
        self.stride = window.stride
        self.padding = "same" if same else window.padding
        self.dilation = window.dilation
        self.groups = window.groups
        self.generic = generic
        self.bias = not (same or generic)

    def forward(self, image, weights, bias=None):
        args = (image.int(), weights.int(), None if bias is None else bias.int(),
                self.stride, self.padding, self.dilation)
        if self.generic:
            return self.op(*args, False, (0,) * len(self.stride), self.groups)
        return self.op(*args, self.groups)
