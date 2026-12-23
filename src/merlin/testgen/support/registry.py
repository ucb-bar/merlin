"""Bounded registry search for functional binary tensor calls with a contraction signature."""

from __future__ import annotations

import warnings

import torch

from merlin.testgen.workload.products import PRODUCT_FORMS, products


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
                KeyError,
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


def source_product(compiled, batched):
    """Check an unquantized source boundary as in incremental-migration's float_registry at 1f0e21cce."""
    from xdsl.dialects.linalg.ops import GenericOp
    from xdsl.ir.affine import AffineMap

    from merlin.compiler.frontend import ir

    def source(value):
        # Batched matmul may insert a shape-preserving expand of each input.
        op = value.owner
        if not isinstance(op, GenericOp) or len(op.inputs) != 1 or len(op.outputs) != 1:
            return value
        arg, = op.inputs
        rank = len(value.type.get_shape())
        body = op.body.block
        if (arg.type == value.type == op.outputs[0].type
                and [m.data for m in op.indexing_maps] == [AffineMap.identity(rank)] * 2
                and [it.data.value for it in op.iterator_types] == ["parallel"] * rank
                and len(body.ops) == 1 and body.last_op.name == "linalg.yield"
                and tuple(body.last_op.operands) == (body.args[0],)):
            return arg
        return value

    recognize = ir.fp32_batched_matmul if batched else ir.fp32_matmul
    block = ir.entry_function(compiled.module).body.block
    matches = [op for op in block.ops if recognize(op)]
    if len(matches) != 1 or len(compiled.original_aten_sites) != 1:
        return False
    op, = matches
    site, = compiled.original_aten_sites
    return (tuple(map(source, op.inputs)) == tuple(block.args)
            and tuple(block.last_op.operands) == tuple(op.results)
            and not any(getattr(step.properties.get("fastmath"), "data", ()) for step in op.body.block.ops)
            and site["site"] in {a.data for a in op.attributes.get("prov.original_sites", ())})


def _ordered_counterexample(recipe):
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
    return (lhs, rhs), golden


def floating_screens(operators, shape, formats, *, ordered_recipe=None):
    """Separate frontend shape evidence from evidence about the mapping's arithmetic."""
    dtypes = {"fp8.e4m3.raw": torch.float8_e4m3fn, "bf16.raw": torch.bfloat16, "fp32.raw": torch.float32}
    operand, accumulator, result_type = (dtypes.get(f.get("name")) for f in formats)
    signatures = dict.fromkeys(((operand, result_type), (accumulator, result_type), (torch.float32, torch.float32)))
    witness = _ordered_counterexample(ordered_recipe) if ordered_recipe else None
    for batched in (False, True):
        for dtype, result in signatures:
            if dtype is None or result is None:
                continue
            matches, outcomes = screen(operators, shape, batched, operand_dtype=dtype, result_dtype=result)
            for op in matches:
                if witness is None:
                    outcomes[str(op)] = "shape_only_unverified"
                    continue
                pair, golden = witness
                inputs = [(x.unsqueeze(0) if batched else x).to(dtype) for x in pair]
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
        if self.form in PRODUCT_FORMS:
            return products(self.product, self.form, (lhs, rhs, *extra))
        raw = self.product(lhs, rhs)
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
