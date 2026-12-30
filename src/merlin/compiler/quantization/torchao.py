"""Bind a selected floating tile contract to a real TorchAO graph rule."""

import torch

from merlin.common.digest import canonical_sha256
from merlin.compiler.interface.tiles import reference_recipe
from merlin.compiler.quantization import block
from merlin.compiler.quantization.codebooks import PairedCodebooks
from merlin.contracts.dialects.virtual import (
    VirtualTileSignature,
    is_anchored,
    virtual_tile_signatures,
)
from merlin.contracts.numerics.recipes import floating_recipe


def pack_finite_fp8(value, profile):
    """Identity-scale E4M3 conversion, using TorchAO for the cast."""
    from torchao.float8.float8_utils import to_fp8_saturated

    limit = profile["max_magnitude"]
    finite = value.clamp(-limit, limit)
    normal_or_zero = torch.where(finite.abs() < profile["flush_below"], finite * 0.0, finite)
    return to_fp8_saturated(normal_or_zero, torch.float8_e4m3fn)


# Export keeps the host packer explicit and type-checked. Device tile lowering
# starts at its two physical payloads, which can also be captured independently.
_encoders: dict[str, tuple[VirtualTileSignature, PairedCodebooks]] = {}


@torch.library.custom_op("merlin_quantization::mx_operands", mutates_args=())
def mx_operands(lhs: torch.Tensor, rhs: torch.Tensor, contract: str) -> tuple[torch.Tensor, torch.Tensor]:
    _, encoder = _encoders[contract]
    if any(not torch.isfinite(operand).all() for operand in (lhs, rhs)):
        raise ValueError("the selected MX operand encoder requires finite inputs")
    return encoder(lhs, rhs)


@mx_operands.register_fake
def _abstract_mx_operands(lhs, rhs, contract):
    signature, _ = _encoders[contract]
    a, w, _ = signature.shapes
    return lhs.new_empty(a, dtype=torch.int8), rhs.new_empty(w, dtype=torch.int8)


class FloatingTileQuantization(torch.nn.Module):
    """Use the selected encoder and typed arithmetic for one logical matmul tile."""

    def __init__(self, design, mapping):
        super().__init__()
        self.signature = virtual_tile_signatures(design).get(mapping)
        if self.signature is None or self.signature.result != "bf16" or is_anchored(design, mapping):
            raise ValueError(f"{design.name}.{mapping} requires a different numerical contract")
        self.recipe = reference_recipe(design, mapping)
        self.identity = (design.name, mapping, design.sha256, self.recipe["contract_sha256"])
        self.profile = floating_recipe(design, mapping)
        self.scale = design.numerics["policy"].get("operand_scale")
        self.encoding = None
        if self.signature.lane_precision:
            if self.scale is None or self.scale["exponent_shift"] != 0:
                raise ValueError("the selected MX operand encoder requires unshifted E8M0 scales")
            if self.signature.codebook is not None:
                self.encoding = canonical_sha256({"tile": self.identity, "scale": self.scale})
                _encoders[self.encoding] = self.signature, PairedCodebooks(
                    design, mapping, self.signature, self.scale, block)
            else:
                self.direct_operands = block.DirectTileOperands(self.signature, self.scale)
        elif self.profile is None:
            raise ValueError(f"{design.name}.{mapping} has no executable floating operand encoder")

    def encode(self, lhs, rhs):
        """Pack both live operands to their physical tile types."""
        if self.signature.lane_precision:
            return (mx_operands(lhs, rhs, self.encoding) if self.encoding is not None
                    else self.direct_operands(lhs, rhs))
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
        if self.encoding is not None:
            # A paired encoder fits its tables before padding. Preserve the common
            # logical depth, including a partial block, on both source operands.
            lhs = node.args[0]
            value = lhs.meta.get("val") if isinstance(lhs, torch.fx.Node) else None
            if (not isinstance(value, torch.Tensor) or value.ndim != 2
                    or not isinstance(value.shape[1], int) or not 0 < value.shape[1] <= k):
                return f"expected a paired operand with reduction depth in [1, {k}]"
            k = value.shape[1]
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
