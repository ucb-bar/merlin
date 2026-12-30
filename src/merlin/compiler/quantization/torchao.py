"""Bind a selected floating tile contract to a real TorchAO graph rule."""

import torch

from merlin.compiler.quantization import block
from merlin.common.digest import canonical_sha256
from merlin.compiler.interface.tiles import reference_recipe
from merlin.contracts.dialects.virtual import is_anchored, virtual_tile_signatures
from merlin.contracts.numerics.recipes import floating_recipe


def pack_finite_fp8(value, profile):
    """Identity-scale E4M3 conversion, using TorchAO for the cast."""
    from torchao.float8.float8_utils import to_fp8_saturated

    limit = profile["max_magnitude"]
    finite = value.clamp(-limit, limit)
    normal_or_zero = torch.where(finite.abs() < profile["flush_below"], finite * 0.0, finite)
    return to_fp8_saturated(normal_or_zero, torch.float8_e4m3fn)


def tile_product(activation, weight, identity, mnk):
    """Accumulate a pair of encoded strips in K order, preserving the BF16 continuation."""
    from m2m.contract_tile import tile

    m, n, k = mnk
    if (not 0 < len(activation) <= m or not 0 < len(weight) <= n or not activation.shape[1]
            or activation.shape[1] != weight.shape[1] or activation.shape[1] % k):
        raise ValueError("expected one pair of encoded strips with the same padded depth")
    a = torch.nn.functional.pad(activation, (0, 0, 0, m - len(activation))) if len(activation) < m else activation
    b = torch.nn.functional.pad(weight, (0, 0, 0, n - len(weight))) if len(weight) < n else weight
    result = None
    for x, w in zip(a.split(k, 1), b.split(k, 1), strict=True):
        result = tile(x.contiguous(), w.contiguous(), *identity, result)
    return result[:len(activation), :len(weight)] if len(activation) < m or len(weight) < n else result


# Export keeps the host packer explicit and type-checked. Device tile lowering
# starts at its two physical payloads, which can also be captured independently.
_encoders = {}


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
            if self.signature.packed_format and self.signature.packed_format != "fp4":
                self.encoding = canonical_sha256({"tile": self.identity, "scale": self.scale})
                from merlin.compiler.quantization.codebooks import PairedCodebooks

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

    def product(self, lhs, rhs):
        """Quantize before splitting the output grid. No scales are implicit across tiles."""
        if not self.signature.seeded_fp8:
            raise ValueError("a grid requires seeded, transposed FP8 tiles")
        m, n, k = self.signature.mnk
        tail = -lhs.shape[1] % k
        if tail:
            lhs, rhs = torch.nn.functional.pad(lhs, (0, tail)), torch.nn.functional.pad(rhs, (0, 0, 0, tail))
        a, w = self.encode(lhs, rhs)
        return torch.cat([torch.cat([tile_product(x, y, self.identity, self.signature.mnk) for y in w.split(n)], 1)
                          for x in a.split(m)])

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


PRODUCTS = (torch.ops.aten.linear.default, torch.ops.aten.matmul.default,
            torch.ops.aten.mm.default, torch.ops.aten.bmm.default, torch.ops.aten.conv2d.default)


def is_product(node):
    """A default 1x1 convolution is a projection at each pixel. Other windows need their own lowering."""
    if node.target != torch.ops.aten.conv2d.default:
        return node.target in PRODUCTS or node.target == torch.ops.aten.scaled_dot_product_attention.default
    if node.kwargs or len(node.args) not in (2, 3):
        return False
    image, weight = (arg.meta.get("val") for arg in node.args[:2])
    return (isinstance(image, torch.Tensor) and image.ndim == 4
            and isinstance(weight, torch.Tensor) and weight.shape[2:] == (1, 1))


def _matrices(lhs, rhs, operator, role):
    """A shared projection groups tokens as rows. Independent matrices keep their own scales."""
    if operator == torch.ops.aten.conv2d.default:
        lhs, rhs = lhs.permute(0, 2, 3, 1), rhs.flatten(1)
    if rhs.ndim == 2 and not role:
        right = rhs.T if operator in (torch.ops.aten.linear.default, torch.ops.aten.conv2d.default) else rhs
        return (*lhs.shape[:-1], right.shape[-1]), [(lhs.flatten(0, -2), right)]
    batch = torch.broadcast_shapes(lhs.shape[:-2], rhs.shape[:-2])

    def panels(x):
        return x.expand(*batch, *x.shape[-2:]).reshape(-1, *x.shape[-2:]).unbind()

    return (*batch, lhs.shape[-2], rhs.shape[-1]), zip(panels(lhs), panels(rhs), strict=True)


class _Projection(torch.nn.Module):
    """Keep the original module's FP32 interface, bias and surrounding operations."""

    def __init__(self, products, operator, role):
        super().__init__()
        self.products = products
        self.operator = operator
        self.role = role

    def forward(self, lhs, rhs, bias=None):
        shape, pairs = _matrices(lhs, rhs, self.operator, self.role)
        results = [op(x, w) for op, (x, w) in zip(self.products, pairs, strict=True)]
        result = results[0] if len(results) == 1 else torch.cat(results)
        if result.shape != shape:
            result = result.reshape(shape)
        result = result.float()
        if bias is not None:
            result = result + bias
        return result.permute(0, 3, 1, 2).contiguous() if self.operator == torch.ops.aten.conv2d.default else result


def module_quantizer(design, mapping, model, inputs, *, variant="tensor"):
    """Bind a calibrated product to each matrix or linear projection of an exported module."""
    from m2m.quantize.authored import AuthoredQuantizer, AuthoredRule
    from m2m.quantize.recipe import spell_attention

    from merlin.compiler.quantization.anchored import CalibratedMatmul, scaling
    from merlin.compiler.quantization.dataflow import attention_products
    from merlin.testgen.workload.tile_references import register_tile

    signature = virtual_tile_signatures(design).get(mapping)
    if not signature or not signature.seeded_fp8:
        raise ValueError("module quantization requires seeded, transposed FP8 to BF16 tiles")
    if not isinstance(model, torch.export.ExportedProgram):
        raise ValueError("expected a PyTorch exported program for module quantization")
    sites = {}
    anchored = is_anchored(design, mapping)
    head_scales = anchored and "attention" in scaling(design, mapping, recipe=variant)
    if not anchored:
        if variant != "tensor":
            raise ValueError("unscaled FP8 tiles take no scale recipe")
        adapter = FloatingTileQuantization(design, mapping)
        register_tile(adapter.recipe, {"kind": "ordered_fp8_bf16", "unit": design.name,
                                       "output_shape": signature.mnk[:2]})

    def prepare(module):
        for row in spell_attention(module):
            if row["status"] == "kept":
                raise ValueError(f"{row['node']}: cannot decompose attention with {row['why']}")
        if head_scales:
            for node, role in attention_products(module.graph).items():
                node.meta["attention_role"] = role
        return module

    def site(node):
        if not is_product(node) or node.kwargs or len(node.args) not in (2, 3):
            return None
        operands = [arg.meta.get("val") if isinstance(arg, torch.fx.Node) else None for arg in node.args[:2]]
        if all(isinstance(x, torch.Tensor) and x.ndim >= 2 and x.dtype == torch.float32
               and x.device.type == "cpu" and min(x.shape) > 0 for x in operands):
            return node.name, node.target, node.meta.get("attention_role"), *(x.shape for x in operands)
        return None

    class Calibration(torch.fx.Interpreter):
        def run_node(self, node):
            if node.op == "call_function" and (key := site(node)):
                args, _ = self.fetch_args_kwargs_from_env(node)
                lhs, rhs = args[:2]
                role = node.meta.get("attention_role")
                _, pairs = _matrices(lhs, rhs, node.target, role)
                products = [CalibratedMatmul(design, mapping, x, w, variant=variant, role=role)
                            if anchored else adapter.product for x, w in pairs]
                sites[key] = _Projection(torch.nn.ModuleList(products) if anchored else products, node.target, role)
            return super().run_node(node)

    class ModuleQuantizer(AuthoredQuantizer):
        def annotate(self, module):
            super().annotate(prepare(module))
            for node in module.graph.nodes:
                if role := node.meta.get("attention_role"):
                    node.meta["m2m_authored_annotation"]["role"] = role
            return module

    def check(node):
        if site(node) not in sites:
            return "expected a calibrated CPU FP32 matrix product with the same operand shapes"

    with torch.no_grad():
        Calibration(prepare(model.module())).run(*inputs)
    return ModuleQuantizer([AuthoredRule(op, None, check, mapping, bind=lambda node: sites[site(node)])
                            for op in PRODUCTS])
