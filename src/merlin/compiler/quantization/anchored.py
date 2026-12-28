"""TorchAO binding for a per-instruction anchored dot with BF16 continuation."""

import math

import torch

from merlin.compiler.interface.tiles import reference_recipe
from merlin.contracts.dialects.virtual import is_anchored, virtual_tile_signatures


def recipe(design, mapping):
    if not is_anchored(design, mapping):
        raise ValueError("expected anchored integer accumulation")
    return reference_recipe(design, mapping)


def instruction_inputs(activation, weight, step):
    if activation.shape[1] != weight.shape[1] or activation.shape[1] % step:
        raise ValueError("pack both operand rows to whole instruction windows")
    return tuple(x[:, offset:offset + step].contiguous() for offset in range(0, activation.shape[1], step)
                 for x in (activation, weight))


def _exponent(value, maximum):
    peak = value.bfloat16().abs().amax().item()
    if not math.isfinite(peak):
        raise ValueError("expected finite BF16 calibration operands")
    return math.frexp(peak)[1] - math.frexp(maximum)[1] if peak else 0


def _encode(value, exponent, padding):
    from torchao.float8.float8_utils import to_fp8_saturated

    source = value.bfloat16().float()
    scaled = source * math.ldexp(1., -exponent)
    fmt = torch.finfo(torch.float8_e4m3fn)
    keep = ((source.abs() >= torch.finfo(torch.bfloat16).smallest_normal)
            & (scaled.abs() >= fmt.smallest_normal * (1 - fmt.eps / 4)))
    return to_fp8_saturated(torch.nn.functional.pad(torch.where(keep, scaled, 0.), (0, padding)),
                            torch.float8_e4m3fn)


class CalibratedMatmul(torch.nn.Module):
    """Choose one exponent per complete operand, then round after each K window."""

    def __init__(self, design, mapping, lhs, rhs):
        super().__init__()
        from merlin.testgen.workload.tile_references import register_tile

        body = recipe(design, mapping)
        policy = design.reduction_policy(mapping)
        scale, encoding = policy["scale"], policy["encoding"]
        if (encoding.get("finite_max") != torch.finfo(torch.float8_e4m3fn).max
                or encoding.get("rounding") != "rne" or encoding.get("underflow") != "flush_after_rounding"
                or encoding.get("zero") != "positive" or scale.get("kind") != "power_of_two"
                or scale.get("constant_over") != "reduction" or scale.get("restore") != "after_last_readout"):
            raise ValueError("unsupported FP8 scale or rounding policy")
        self.m, self.n, self.step = virtual_tile_signatures(design)[mapping].mnk
        a, b = torch.as_tensor(lhs), torch.as_tensor(rhs)
        if (a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0] or min(*a.shape, *b.shape) == 0
                or a.dtype != b.dtype or a.dtype != torch.float32):
            raise ValueError("expected compatible nonempty FP32 matrices")
        self.rows, self.depth, self.columns = a.shape[0], a.shape[1], b.shape[1]
        self.exponents = tuple(_exponent(x, encoding["finite_max"]) for x in (a, b))
        if (not all(scale["exponent"][0] <= x <= scale["exponent"][1] for x in self.exponents)
                or not scale["sum"][0] <= sum(self.exponents) <= scale["sum"][1]):
            raise ValueError("calibrated exponent outside the declared domain")
        self.restore_scale = math.ldexp(1., sum(self.exponents))
        self.identity = register_tile(body, {"kind": "anchored_fp8_bf16", "unit": design.name,
                                             "output_shape": [self.m, self.n]})

    def pack(self, lhs, rhs):
        if (lhs.ndim != 2 or rhs.ndim != 2 or lhs.shape[1] != self.depth or rhs.shape[0] != self.depth
                or not 0 < len(lhs) <= self.rows or not 0 < rhs.shape[1] <= self.columns):
            raise ValueError("expected a leading window with the full calibrated depth")
        torch._assert_async(torch.isfinite(lhs.bfloat16()).all() & torch.isfinite(rhs.bfloat16()).all(),
                            "expected finite BF16 source operands")
        tail = -self.depth % self.step
        return _encode(lhs, self.exponents[0], tail), _encode(rhs.T, self.exponents[1], tail)

    def _product(self, a, b):
        from m2m.contract_tile import tile

        rows, columns = len(a), len(b)
        if rows < self.m:
            a = torch.nn.functional.pad(a, (0, 0, 0, self.m - rows))
        if columns < self.n:
            b = torch.nn.functional.pad(b, (0, 0, 0, self.n - columns))
        result = None
        for pos in range(0, self.depth, self.step):
            result = tile(a[:, pos:pos+self.step].contiguous(), b[:, pos:pos+self.step].contiguous(),
                          *self.identity, result)
        restored = (result.float() * self.restore_scale).bfloat16()
        for value in (result, restored):
            normal = torch.isfinite(value) & (value.abs() >= torch.finfo(torch.bfloat16).smallest_normal)
            torch._assert_async(torch.where(result == 0, value == 0, normal).all(), "invalid BF16 readout")
        return restored[:rows, :columns]

    def forward(self, lhs, rhs):
        a, b = self.pack(lhs, rhs)
        left, right = a.split(self.m), b.split(self.n)
        return torch.cat([torch.cat([self._product(a, w) for w in right], dim=1) for a in left], dim=0)

    def _check(self, node):
        if len(node.args) != 2 or node.kwargs:
            return "expected two positional matmul operands"
        for arg, shape in zip(node.args, ((self.rows, self.depth), (self.depth, self.columns)), strict=True):
            value = arg.meta.get("val") if isinstance(arg, torch.fx.Node) else None
            if (not isinstance(value, torch.Tensor) or value.shape != shape
                    or value.dtype != torch.float32 or value.device.type != "cpu"):
                return f"expected a calibrated CPU FP32 operand of shape {shape}"
        return None

    def quantizer(self):
        from m2m.quantize.authored import AuthoredQuantizer, AuthoredRule

        return AuthoredQuantizer([
            AuthoredRule(torch.ops.aten.matmul.default, self, self._check, "merlin.anchored_matmul", torch.bfloat16),
        ])
