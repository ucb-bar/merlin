"""TorchAO binding for a per-instruction anchored dot with BF16 continuation."""

import math

import torch

from merlin.compiler.interface.tiles import reference_recipe
from merlin.contracts.dialects.virtual import is_anchored, virtual_tile_signatures


def recipe(design, mapping):
    if not is_anchored(design, mapping):
        raise ValueError("expected anchored integer accumulation")
    return reference_recipe(design, mapping)


def scaling(design, mapping, *, recipe="tensor"):
    """Bind source groups to the output rows and columns of the selected mapping."""
    scale = design.reduction_policy(mapping)["scale"]
    options = scale.get("recipes", {})
    if recipe == "tensor":
        spec = {"activation": "static", "weight": "tensor", "activation_rule": "reference", "weight_rule": "reference"}
    elif isinstance(recipe, str) and recipe in options:
        spec = options[recipe]
    else:
        raise ValueError(f"{mapping} does not declare scale recipe {recipe!r}")
    rules = ("reference", "never_clip")
    required = {"activation", "weight", "activation_rule", "weight_rule"}
    if (not isinstance(spec, dict) or set(spec) - {"attention"} != required
            or spec["activation"] not in ("static", "block") or spec["weight"] not in ("tensor", "panel")
            or any(spec[key] not in rules for key in ("activation_rule", "weight_rule"))):
        raise ValueError("unsupported source scale grouping or exponent rule")
    if "attention" in spec:
        head = spec["attention"]
        if not isinstance(head, dict) or set(head) != {"qkv", "probability"} or head["qkv"] not in rules:
            raise ValueError("expected a per-head scale rule for both attention products")
        lo, hi = scale["exponent"]
        p = head["probability"]
        if p not in rules and not (type(p) is int and lo <= p <= hi):
            raise ValueError("invalid probability scale rule or exponent")
    m, n, _ = virtual_tile_signatures(design)[mapping].mnk
    return {**spec, "recipe": recipe, "activation_rows": m if spec["activation"] == "block" else None,
            "weight_rows": n if spec["weight"] == "panel" else None}


def instruction_inputs(activation, weight, step):
    if activation.shape[1] != weight.shape[1] or activation.shape[1] % step:
        raise ValueError("pack both operand rows to whole instruction windows")
    return tuple(x[:, offset:offset + step].contiguous() for offset in range(0, activation.shape[1], step)
                 for x in (activation, weight))


def _exponent(value, maximum, *, never_clip=False):
    peak = value.bfloat16().abs().amax().item()
    if not math.isfinite(peak):
        raise ValueError("expected finite BF16 calibration operands")
    exponent = math.frexp(peak)[1] - math.frexp(maximum)[1] if peak else 0
    return exponent + int(never_clip and peak > math.ldexp(maximum, exponent))


def _power(exponent):
    return torch.exp2(exponent) if isinstance(exponent, torch.Tensor) else math.ldexp(1., exponent)


def _encode(value, exponent, padding):
    from torchao.float8.float8_utils import to_fp8_saturated

    source = value.bfloat16().float()
    scaled = source * _power(-exponent)
    fmt = torch.finfo(torch.float8_e4m3fn)
    keep = ((source.abs() >= torch.finfo(torch.bfloat16).smallest_normal)
            & (scaled.abs() >= fmt.smallest_normal * (1 - fmt.eps / 4)))
    return to_fp8_saturated(torch.nn.functional.pad(torch.where(keep, scaled, 0.), (0, padding)),
                            torch.float8_e4m3fn)


class CalibratedMatmul(torch.nn.Module):
    """Calibrate over full K. Round every K window and restore once per output tile."""

    def __init__(self, design, mapping, lhs, rhs, *, variant="tensor", role=None):
        super().__init__()
        from merlin.testgen.workload.tile_references import register_tile

        body = recipe(design, mapping)
        groups = scaling(design, mapping, recipe=variant)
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
        self.scale, self.maximum = scale, encoding["finite_max"]
        self.offset = math.floor(math.log2(self.maximum))
        self.identity = register_tile(body, {"kind": "anchored_fp8_bf16", "unit": design.name,
                                             "output_shape": [self.m, self.n]})
        if role is not None and (role not in ("qk", "pv") or "attention" not in groups):
            raise ValueError("expected a declared attention scale for this product")
        self.head = None
        if role:
            rules = groups["attention"]
            self.head = rules["probability" if role == "pv" else "qkv"], rules["qkv"]
            return
        self.never_clip = groups["activation_rule"] == "never_clip"
        self.activation = None if groups["activation_rows"] else _exponent(a, self.maximum, never_clip=self.never_clip)
        panels = b.T.split(self.n) if groups["weight_rows"] else (b,)
        self.weights = tuple(_exponent(w, self.maximum, never_clip=groups["weight_rule"] == "never_clip")
                             for w in panels)
        lo, hi = scale["exponent"]
        lower, upper = scale["sum"]
        if (any(not lo <= w <= hi for w in self.weights)
                or self.activation is not None and (not lo <= self.activation <= hi
                    or any(not lower <= self.activation + w <= upper for w in self.weights))):
            raise ValueError("calibrated exponent outside the declared domain")

    def _live_exponent(self, block, never_clip):
        """The peak and the no-clipping correction stay in the exported graph."""
        peak = block.bfloat16().float().abs().amax(dim=1, keepdim=True).amax(dim=0, keepdim=True)
        exponent = torch.floor(torch.log2(torch.where(peak == 0, 1., peak))) - self.offset
        exponent = torch.where(peak == 0, 0., exponent)
        if never_clip:
            exponent = torch.where(peak > self.maximum * torch.exp2(exponent), exponent + 1., exponent)
        lo, hi = self.scale["exponent"]
        torch._assert_async(((lo <= exponent) & (exponent <= hi)).all(), "invalid live exponent")
        return exponent

    def _operands(self, lhs, rhs):
        if (lhs.ndim != 2 or rhs.ndim != 2 or lhs.shape[1] != self.depth or rhs.shape[0] != self.depth
                or not 0 < len(lhs) <= self.rows or not 0 < rhs.shape[1] <= self.columns):
            raise ValueError("expected a leading window with the full calibrated depth")
        torch._assert_async(torch.isfinite(lhs.bfloat16()).all() & torch.isfinite(rhs.bfloat16()).all(),
                            "expected finite BF16 source operands")
        tail = -self.depth % self.step

        def panels(value, rows, shifts):
            if len(shifts) == 1:
                packed = _encode(value, shifts[0], tail)
                return [(row, shifts[0]) for row in packed.split(rows)]
            result = []
            for index, block in enumerate(value.split(rows)):
                shift = shifts[index] if shifts else self._live_exponent(block, self.never_clip)
                result.append((_encode(block, shift, tail), shift))
            return result

        if self.head:
            # Both operands are live. Every tile within a head uses the same scale over all K.
            a, rule = self.head
            if isinstance(a, str):
                a = self._live_exponent(lhs, a == "never_clip")
            b = self._live_exponent(rhs, rule == "never_clip")
            return panels(lhs, self.m, (a,)), panels(rhs.T, self.n, (b,))
        left = panels(lhs, self.m, () if self.activation is None else (self.activation,))
        return left, panels(rhs.T, self.n, self.weights)

    def pack(self, lhs, rhs):
        left, right = self._operands(lhs, rhs)
        return torch.cat([a for a, _ in left]), torch.cat([w for w, _ in right])

    def _product(self, left, right):
        from merlin.compiler.quantization.torchao import tile_product

        a, x = left
        b, w = right
        shift = x + w
        if isinstance(shift, torch.Tensor):
            lo, hi = self.scale["sum"]
            torch._assert_async(((lo <= shift) & (shift <= hi)).all(), "invalid paired exponent")
        result = tile_product(a, b, self.identity, (self.m, self.n, self.step))
        restored = (result.float() * _power(shift)).bfloat16()
        for value in (result, restored):
            normal = torch.isfinite(value) & (value.abs() >= torch.finfo(torch.bfloat16).smallest_normal)
            torch._assert_async(torch.where(result == 0, value == 0, normal).all(), "invalid BF16 readout")
        return restored

    def forward(self, lhs, rhs):
        left, right = self._operands(lhs, rhs)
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
