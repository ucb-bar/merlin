"""Outline complete, numerically bound attention heads from an authored FX graph."""

import math

import torch
from m2m.contract_tile import tile
from torch.nn.functional import pad

from .scaled import _bound, _pack, tree_softmax


def _panels(x, *, repeat=False):
    """Pad dead columns with zero and keep padded queries in the softmax domain."""
    if repeat:
        x = torch.cat((x, x[:1].expand(-len(x) % 32, -1)))
    full = pad(x, (0, -x.shape[1] % 32, 0, -len(x) % 32))
    return tuple(panel.contiguous() for row in full.split(32) for panel in row.split(32, 1))


class PackedHead(torch.nn.Module):
    """A single invocation takes live panels, a mask and two BF16 scale columns."""

    def __init__(self, product, shape, scale):
        super().__init__()
        self.product, self.shape, self.scale = product, shape, scale
        self.rows, self.depth, self.keys, self.channels = ((n + 31) // 32 for n in shape)

    def pack(self, q, kt, v, keep):
        """Recompute each exponent over its entire logical operand on every call."""
        product = self.product
        policy = product.source
        rows, width, keys, channels = self.shape
        if (q.shape != (rows, width) or kt.shape != (width, keys) or v.shape != (keys, channels)
                or keep.shape != (rows, keys) or keep.dtype != torch.bool):
            raise ValueError("expected a complete attention head with its boolean mask")
        torch._assert_async(keep.any(-1).all(), "attention requires at least one visible key per row")
        a, b, c = (product.exponent(x, policy["qkv"]) for x in (q, kt, v))
        shifts = a + b, c + policy["probability"]
        for shift in shifts:
            _bound(shift, product.scale["sum"], "paired exponent outside the numerical contract")
        factors = torch.exp2(shifts[0]) * self.scale, torch.exp2(shifts[1])
        # Even cancellation at the finest product step must leave a normal BF16 or zero.
        fp8 = torch.finfo(torch.float8_e4m3fn)
        minimum = torch.finfo(torch.bfloat16).tiny / (fp8.tiny * fp8.eps) ** 2
        for factor in factors:
            _bound(factor, (minimum, 1.), "expected normal, non-increasing scale factors")
        masks = (torch.where(panel, torch.inf, -torch.inf).bfloat16() for panel in _panels(keep, repeat=True))
        columns = (f.bfloat16().reshape(1).expand(32).contiguous() for f in factors)
        return (*_panels(_pack(q, a), repeat=True), *_panels(_pack(kt.T, b)), *_panels(_pack(v.T, c)),
                *masks, *columns)

    def forward(self, *args):
        panels = iter(args[:-2])

        def grid(rows, depth):
            return [[next(panels) for _ in range(depth)] for _ in range(rows)]

        def dot(lhs, rhs, factor):
            result = None
            for x, y in zip(lhs, rhs, strict=True):
                result = tile(x, y, *self.product.identity, result)
            return (result.float() * factor.float()).bfloat16()

        query, key = grid(self.rows, self.depth), grid(self.keys, self.depth)
        value, masks = grid(self.channels, self.keys), grid(self.rows, self.keys)
        outputs = []
        for row, limits in zip(query, masks, strict=True):
            logits = [torch.minimum(dot(row, col, args[-2]), limit)
                      for col, limit in zip(key, limits, strict=True)]
            probabilities = tree_softmax(torch.cat(logits, 1), -1)
            packed = _pack(probabilities, self.product.source["probability"]).split(32, 1)
            outputs.extend(dot(packed, col, args[-1]) for col in value)
        return tuple(outputs)

    def unpack(self, panels):
        rows, _, _, channels = self.shape
        grid = torch.stack(panels).reshape(self.rows, self.channels, 32, 32)
        return grid.transpose(1, 2).reshape(self.rows * 32, -1)[:rows, :channels].contiguous()


class _Heads(torch.nn.Module):
    def __init__(self, device):
        super().__init__()
        self.device = device

    def forward(self, q, kt, v, keep):
        keep = keep.expand(*q.shape[:-1], kt.shape[-1])
        heads = (x.reshape(-1, *x.shape[-2:]) for x in (q, kt, v, keep))
        results = [self.device.unpack(self.device(*self.device.pack(*args))) for args in zip(*heads, strict=True)]
        return torch.stack(results).reshape(*q.shape[:-1], v.shape[-1]).to(q.dtype)


def _match(model, pv, product):
    """Follow only private score edges. A role annotation alone cannot place an op."""
    aten = torch.ops.aten
    interior = []

    def authored(node, role, operation):
        if node is None or node.op != "call_module":
            return False
        site = node.meta.get("m2m_authored_annotation", {})
        return (site.get("role") == role and site.get("status") == "replaced"
                and site.get("quantization") == product.source
                and getattr(model.get_submodule(node.target), "operation", None) == operation)

    def private(node):
        while isinstance(node, torch.fx.Node):
            checks = [user for user in node.users if user.target == aten._assert_tensor_metadata.default]
            if len(node.users) != 1 + len(checks):
                return None
            interior.extend((*checks, node))
            if node.target != aten.to.dtype or node.meta["val"].dtype != node.args[0].meta["val"].dtype:
                return node
            node = node.args[0]
        return None

    if not authored(pv, "pv", product.heads):
        return None
    softmax = private(pv.args[0])
    if not authored(softmax, "softmax", tree_softmax):
        return None
    where = private(softmax.args[0])
    if where is None or where.target != aten.where.ScalarOther:
        return None
    keep, scores, masked = where.args
    scaled = private(scores)
    if (scaled is None or scaled.target not in (aten.mul.Tensor, aten.mul_.Tensor)
            or masked not in (torch.finfo(torch.float32).min, -math.inf)):
        return None
    qk = private(scaled.args[0])
    scale = scaled.args[1]
    if (not authored(qk, "qk", product.heads) or not isinstance(scale, (float, int))
            or not 0 < scale <= 1 or not math.log2(scale).is_integer()):
        return None
    # Moving the QK read down to PV may not cross a write to an aliased input.
    op = qk.next
    while op is not pv:
        if op is not scaled and getattr(getattr(op.target, "_schema", None), "is_mutable", False):
            return None
        op = op.next
    q, kt = qk.args
    v = pv.args[1]
    if any(n.meta["val"].dtype != torch.float32 for n in (q, kt, v, softmax, scores)):
        return None
    if q.meta["val"].shape[:-2] != v.meta["val"].shape[:-2]:
        return None
    shape = (*q.meta["val"].shape[-2:], *v.meta["val"].shape[-2:])
    return PackedHead(product, shape, scale), (q, kt, v, keep), interior


def outline_attention(model, product):
    """Keep host producers and consumers in place. Return the per-head device modules."""
    if (product.source.get("softmax") != "bf16_tree32_q12" or type(product.source["probability"]) is not int
            or (product.m, product.n, product.k) != (32, 32, 32)):
        return []
    devices = []
    graph = model.graph
    for node in list(graph.nodes):
        match = _match(model, node, product)
        if match is None:
            continue
        device, args, interior = match
        model.set_submodule(node.target, _Heads(device))
        node.args, node.kwargs = args, {}
        for op in interior:
            graph.erase_node(op)
        devices.append(device)
    if devices:
        graph.lint()
        model.delete_all_unused_submodules()
        model.recompile()
    return devices
