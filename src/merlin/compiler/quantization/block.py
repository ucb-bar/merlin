"""TorchAO rules for block-scaled operands with an explicit scale plane.

Adapted from upstream torchao_block.py (Apache-2.0). See NOTICE for source and revision.
"""

import torch


# The type spelling is an encoding identity. The spec selects which identities
# the device admits and supplies the block geometry and exponent policy.
ELEMENT_TYPES = {"fp8.e4m3.raw": "f8E4M3FN", "e5m2": "f8E5M2", "e3m2": "f6E3M2FN",
                 "e2m3": "f6E2M3FN", "e2m1": "f4E2M1FN"}


def element_types(design):
    rows = design.numerics["policy"]["projection_formats"]
    return {entry["name"]: ELEMENT_TYPES[entry["name"]] for row in rows
            for field in ("operand", "alternate_operand") if (entry := row.get(field)) is not None}


def _scale(design, name):
    policy = design.numerics["policy"]
    scale = policy[name] if name in policy else design.evaluation[name]
    # The shifted MoE declaration inherits the base scale codec and changes its exponent offset.
    return policy["operand_scale"] | scale


class ScaleBytes(torch.nn.Module):
    """Decode the scale byte declared for one operand stream."""

    def __init__(self, codec="E8M0", *, base=0):
        super().__init__()
        if type(base) is not int or not -128 <= base <= 127:
            raise ValueError("MX scale base is a signed byte")
        self.base = base
        relative = {f"E{e}M{8 - e}_unsigned_relative_base": 8 - e for e in range(2, 8)}
        widths = {"E8M0": 0, "E8M0_RNE": 0, **relative}
        if codec not in widths:
            raise ValueError(f"unknown MX scale encoding {codec!r}")
        self.fraction_bits = widths[codec]

    def forward(self, codes):
        from m2m.ir.float_storage import decode

        if not self.fraction_bits:
            return decode(codes, "f8E8M0FNU")
        width = self.fraction_bits
        bits = codes.int() & 255
        exponent = ((bits >> width) + self.base).clamp(-127, 127)
        fraction = (bits & ((1 << width) - 1)).float() / (1 << width)
        return torch.exp2(exponent.float()) * (1.0 + fraction)


class BlockScaledOperand(torch.nn.Module):
    """Produce unpacked element codes and one E8M0 scale byte per K block."""

    def __init__(self, element, *, axis, scale):
        super().__init__()
        self.element = element
        self.axis = axis
        self.block_size = scale["elements"]
        self.bias = scale["bias"]
        self.minimum = scale["minimum_absmax"]
        self.shift = scale["exponent_shift"]
        self.last_finite = scale["nonfinite_code"] - 1
        if scale["codec"] != "E8M0" or self.bias != 127 or self.last_finite != 254:
            raise ValueError("expected a finite E8M0 operand scale")
        self.decode_scales = ScaleBytes(scale["codec"])

    def forward(self, value):
        from m2m.ir.float_storage import encode

        torch._assert_async(torch.isfinite(value).all(), "MX block scaling requires finite lanes")
        rows = value.transpose(self.axis, -1)
        tail = -rows.shape[-1] % self.block_size
        padded = torch.nn.functional.pad(rows.contiguous(), (0, tail)) if tail else rows.contiguous()
        groups = padded.unflatten(-1, (-1, self.block_size))
        peak = groups.abs().amax(dim=-1, keepdim=True).clamp_min(self.minimum)
        # Read floor(log2(peak)) from its normal FP32 exponent field. This
        # preserves the exact bucket just below each power of two.
        exponent = (peak.contiguous().view(torch.int32) >> 23) - 127 - self.shift
        codes = (exponent + self.bias).clamp(0, self.last_finite)
        factors = torch.exp2((codes - self.bias).float())
        normalized = torch.where(groups == 0, 0.0, groups / factors)
        packed = encode(normalized, self.element).flatten(-2)[..., :rows.shape[-1]]
        return packed.transpose(self.axis, -1), codes.to(torch.int8).squeeze(-1).transpose(self.axis, -1)

    def restore(self, codes, scales):
        """Apply the E8M0 scale on the original K axis, including a final partial block."""
        from m2m.ir.float_storage import decode

        rows = codes.transpose(self.axis, -1)
        factors = self.decode_scales(scales.transpose(self.axis, -1))
        factors = factors.unsqueeze(-1).expand(*factors.shape, self.block_size).flatten(-2)
        return (decode(rows, self.element) * factors[..., :rows.shape[-1]]).transpose(self.axis, -1)


class DirectTileOperands(torch.nn.Module):
    """Form scale-bearing byte buffers for the selected direct FP4 or FP8 tile."""

    def __init__(self, signature, scale):
        super().__init__()
        self.fp4 = signature.packed_format == "fp4"
        if signature.packed_format not in ("", "fp4"):
            raise ValueError("codebook-backed tile operands need a codebook binding")
        m, n, k = signature.mnk
        if (self.fp4 and (m % 2 or n % 2)) or k % scale["elements"]:
            raise ValueError("direct tile geometry does not align with packing and scales")
        element = "f4E2M1FN" if self.fp4 else "f8E4M3FN"
        self.activation = BlockScaledOperand(element, axis=1, scale=scale)
        self.weight = BlockScaledOperand(element, axis=0, scale=scale)

    @staticmethod
    def _nibbles(value):
        return (value[..., ::2].int() + 16 * value[..., 1::2].int()).to(torch.int8)

    def forward(self, lhs, rhs):
        a, sa = self.activation(lhs)
        b, sb = self.weight(rhs)
        if not self.fp4:
            return torch.cat((a, sa), dim=1), torch.cat((b, sb), dim=0)
        a_pairs = self._nibbles(a.T).T.contiguous()
        b_pairs = self._nibbles(b)
        a_buffer = torch.cat((a_pairs.flatten(), sa.T.contiguous().flatten()))
        b_buffer = torch.cat((b_pairs.flatten(), sb.flatten()))
        return a_buffer.unsqueeze(0), b_buffer.unsqueeze(0)


class BlockScaledMatmul(torch.nn.Module):
    """Use logical MX quantization in a host reference matmul."""

    def __init__(self, design, activation, weight, *, activation_scale="operand_scale", weight_scale="operand_scale"):
        super().__init__()
        types = element_types(design)
        if activation not in types or weight not in types:
            raise ValueError(f"expected declared element formats from {', '.join(types)}")
        self.activation = BlockScaledOperand(types[activation], axis=-1, scale=_scale(design, activation_scale))
        self.weight = BlockScaledOperand(types[weight], axis=-2, scale=_scale(design, weight_scale))

    def forward(self, lhs, rhs):
        return self.activation.restore(*self.activation(lhs)) @ self.weight.restore(*self.weight(rhs))

    @staticmethod
    def _check(node):
        if len(node.args) != 2 or node.kwargs:
            return "expected two positional matmul operands"
        for argument in node.args:
            value = argument.meta.get("val") if isinstance(argument, torch.fx.Node) else None
            if (not isinstance(value, torch.Tensor) or value.ndim != 2 or value.dtype != torch.float32
                    or value.device.type != "cpu" or not all(type(dim) is int and dim > 0 for dim in value.shape)):
                return "expected a static rank-two CPU FP32 operand"
        return None

    def quantizer(self):
        from m2m.quantize.authored import AuthoredQuantizer, AuthoredRule

        return AuthoredQuantizer([
            AuthoredRule(torch.ops.aten.matmul.default, self, self._check, "merlin.block_scaled_matmul"),
        ])
