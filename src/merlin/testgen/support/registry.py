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


def screen(operators, shape, batched, *, operand_dtype, result_dtype):
    """Run abstract kernels on storage-free tensors before considering numerical execution."""
    m, k, n = shape
    prefix = (2,) if batched else ()
    lhs, rhs = [
        torch.empty((*prefix, *dims), device="meta", dtype=operand_dtype)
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


def ordered_screens(operators, shape, recipe):
    """Screen binary calls against a per-step BF16 dot, including a final-rounding counterexample."""
    import numpy as np

    from merlin.verification.design_reference import ordered_fp8

    # Equal dot sums can have different ordered BF16 readouts: 256 + 1 - 256 versus 256 - 256 + 1.
    lhs = torch.tensor([[16., 16., 16.]]).to(torch.float8_e4m3fn)
    rhs = torch.tensor([[16., 16.], [1/16, -16.], [-16., 1/16]]).to(lhs.dtype)
    codes = [x.view(torch.uint8).numpy() for x in (lhs, rhs)]
    exponents = [(a & 0x7f) >> 3 for a in codes]
    lo, hi = recipe["exponent_range"]
    valid = all(np.all((a >= lo) & (a <= hi)) for a in exponents)
    golden = torch.from_numpy(ordered_fp8(*codes)) if valid else None
    for batched in (False, True):
        for dtype, result in ((lhs.dtype, torch.bfloat16), (torch.bfloat16, torch.bfloat16),
                              (torch.float32, torch.float32)):
            matches, outcomes = screen(operators, shape, batched, operand_dtype=dtype, result_dtype=result)
            inputs = [x.to(dtype) for x in (lhs, rhs)]
            if batched:
                inputs = [x.unsqueeze(0) for x in inputs]
            for op in matches:
                if golden is None:
                    outcomes[str(op)] = "rounding_witness_outside_domain"
                    continue
                try:
                    observed = op(*inputs).float()
                except (RuntimeError, NotImplementedError, TypeError, ValueError):
                    outcomes[str(op)] = "eager_refused"
                else:
                    expected = golden.unsqueeze(0) if batched else golden
                    outcomes[str(op)] = ("sample_equal_unverified" if torch.equal(observed, expected)
                                         else "different_numerics")
            yield {"batched": batched, "operand_dtype": str(dtype), "result_dtype": str(result),
                   "outcomes": outcomes, "candidates": [str(op) for op in matches]}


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
