"""Bind an ordered FP8 tile to an authored TorchAO rule.

Adapted from Merlin refactor/incremental-migration at 6c076ccb928c.
"""

from functools import cache

import torch

from merlin.compiler.interface.tiles import reference_recipe
from merlin.contracts.dialects.virtual import virtual_tile_signatures
from merlin.contracts.numerics.recipes import floating_recipe


def pack_finite_fp8(value, profile):
    """Identity-scale E4M3 conversion, using TorchAO for the cast."""
    from torchao.float8.float8_utils import to_fp8_saturated

    limit = profile["max_magnitude"]
    finite = value.clamp(-limit, limit)
    normal_or_zero = torch.where(finite.abs() < profile["flush_below"], finite * 0.0, finite)
    return to_fp8_saturated(normal_or_zero, torch.float8_e4m3fn)


def ordered_product(a, b):
    """Evaluate the ordered BF16 sum on row-major activation and weight rows."""
    x, w = a.float(), b.float()
    acc = torch.zeros((x.shape[0], w.shape[0]), dtype=torch.bfloat16)
    for i in range(x.shape[1]):
        # A pair of four-significand-bit E4M3 operands has an exact BF16 product.
        product = x[:, i:i+1] * w[:, i:i+1].transpose(0, 1)
        acc = (acc.float() + product).to(torch.bfloat16)
    return acc


@cache
def _tile_functions(transposed):
    # model2MLIR requires the same callables on repeated registration of a contract.
    def evaluate(lhs, rhs, seed=None):
        if seed is not None:
            raise ValueError("ordered FP8 requires a zero initial accumulator")
        return ordered_product(lhs, rhs if transposed else rhs.T)

    def shape(lhs, rhs, seed=None):
        columns = rhs.shape[0] if transposed else rhs.shape[1]
        return lhs.new_empty((lhs.shape[0], columns), dtype=torch.bfloat16)

    return evaluate, shape


class FloatingTileQuantization(torch.nn.Module):
    """Use the selected encoder and typed arithmetic for one logical matmul tile."""

    def __init__(self, design, mapping):
        from m2m.contract_tile import register_implementation

        super().__init__()
        self.signature = virtual_tile_signatures(design).get(mapping)
        if self.signature is None or self.signature.result != "bf16" or self.signature.seeded:
            raise ValueError(f"{design.name}.{mapping} needs a separate numerical provider")
        self.recipe = reference_recipe(design, mapping)
        self.identity = (design.name, mapping, design.sha256, self.recipe["contract_sha256"])
        self.profile = floating_recipe(design, mapping)
        if self.profile is None:
            raise ValueError(f"{design.name}.{mapping} has no executable floating operand encoder")
        evaluate, shape = _tile_functions(self.signature.transposed)
        register_implementation(*self.identity, evaluate, fake=shape)

    def encode(self, lhs, rhs):
        """Pack both live operands to their physical tile types."""
        torch._assert_async(torch.isfinite(lhs).all() & torch.isfinite(rhs).all(),
                            "the selected FP8 operand encoder requires finite inputs")
        weight = rhs.T if self.signature.transposed else rhs
        return pack_finite_fp8(lhs, self.profile), pack_finite_fp8(weight, self.profile)

    def forward(self, lhs, rhs):
        from m2m.contract_tile import tile

        activation, weight = self.encode(lhs, rhs)
        return tile(activation, weight, *self.identity)

    def _check(self, node):
        m, n, k = self.signature.mnk
        if len(node.args) != 2 or node.kwargs:
            return "expected two positional matmul operands"
        for operand, shape in zip(node.args, ((m, k), (k, n)), strict=True):
            value = operand.meta.get("val") if isinstance(operand, torch.fx.Node) else None
            if (not isinstance(value, torch.Tensor) or value.shape != shape
                    or value.dtype != torch.float32 or value.device.type != "cpu"):
                return f"expected logical CPU FP32 operand with shape {shape}"
        return None

    def rule(self):
        """Bind the tile encoder and arithmetic to an exact ATen overload."""
        from m2m.quantize.authored import AuthoredRule

        return AuthoredRule(
            operator=torch.ops.aten.matmul.default,
            replacement=self,
            check=self._check,
            name=".".join(self.identity[:2]),
            result_dtype=torch.bfloat16,
        )

    def quantizer(self):
        """Return the TorchAO quantizer for this logical matmul."""
        from m2m.quantize.authored import AuthoredQuantizer

        return AuthoredQuantizer([self.rule()])
