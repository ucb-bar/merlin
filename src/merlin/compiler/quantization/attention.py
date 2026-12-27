"""Outline complete, numerically bound attention heads from an authored FX graph."""

import math

import torch
from torch.nn.functional import pad

from .scaled import _bound, _column, _pack, _reduce, tree_softmax


def _panels(x, *, repeat=False):
    """Pad dead columns with zero and keep padded queries in the softmax domain."""
    if repeat:
        x = torch.cat((x, x[:1].expand(-len(x) % 32, -1)))
    full = pad(x, (0, -x.shape[1] % 32, 0, -len(x) % 32))
    return tuple(panel.contiguous() for row in full.split(32) for panel in row.split(32, 1))


class PackedHead(torch.nn.Module):
    """One or more queries sharing a key, a value and a mask. Each query keeps its own scale."""

    def __init__(self, product, shape, scale, count=1, *, zero_empty_rows=False):
        super().__init__()
        self.product, self.shape, self.scale = product, shape, scale
        self.count = count
        self.zero_empty_rows = zero_empty_rows
        self.rows, self.depth, self.keys, self.channels = ((n + 31) // 32 for n in shape)

    def program_key(self):
        """Only the probability exponent is constant inside the exported head."""
        return self.product.identity, self.shape, self.count, self.product.source["probability"]

    def pack(self, q, kt, v, keep):
        """Recompute each exponent over its entire logical operand on every call."""
        product = self.product
        policy = product.source
        rows, width, keys, channels = self.shape
        query_shape = (rows, width) if self.count == 1 else (self.count, rows, width)
        if (q.shape != query_shape or kt.shape != (width, keys) or v.shape != (keys, channels)
                or keep.shape != (rows, keys) or keep.dtype != torch.bool):
            raise ValueError("expected a complete attention head with its boolean mask")
        if not self.zero_empty_rows:
            torch._assert_async(keep.any(-1).all(), "attention requires at least one visible key per row")
        a, b, c = (product.exponent(x, policy["qkv"]) for x in (q, kt, v))
        shifts = a + b, c + policy["probability"]
        for shift in shifts:
            _bound(shift, product.scale["sum"], "paired exponent outside the numerical contract")
        qk = torch.exp2(shifts[0]) * self.scale
        columns = (_column(f, product.n) for f in qk.reshape(self.count))
        queries = _pack(q, a).reshape(self.count, rows, width)
        masks = (torch.where(panel, torch.inf, -torch.inf).bfloat16() for panel in _panels(keep, repeat=True))
        return (*(p for query in queries for p in _panels(query, repeat=True)),
                *_panels(_pack(kt.T, b)), *_panels(_pack(v.T, c)), *masks,
                *columns, _column(torch.exp2(shifts[1]), product.n))

    def forward(self, *args):
        split = len(args) - self.count - 1
        panels = iter(args[:split])

        def grid(rows, depth):
            return [[next(panels) for _ in range(depth)] for _ in range(rows)]

        def dot(lhs, rhs, factor):
            result = _reduce(self.product.identity, zip(lhs, rhs, strict=True))
            return (result.float() * factor.float()).bfloat16()

        queries = [grid(self.rows, self.depth) for _ in range(self.count)]
        key = grid(self.keys, self.depth)
        value, masks = grid(self.channels, self.keys), grid(self.rows, self.keys)
        outputs = []
        for query, scale in zip(queries, args[split:-1], strict=True):
            for row, limits in zip(query, masks, strict=True):
                logits = [torch.minimum(dot(row, col, scale), limit)
                          for col, limit in zip(key, limits, strict=True)]
                probabilities = tree_softmax(torch.cat(logits, 1), -1)
                packed = _pack(probabilities, self.product.source["probability"]).split(32, 1)
                outputs.extend(dot(packed, col, args[-1]) for col in value)
        return tuple(outputs)

    def unpack(self, panels):
        rows, _, _, channels = self.shape
        grid = torch.stack(panels).reshape(self.count, self.rows, self.channels, 32, 32)
        result = grid.transpose(2, 3).reshape(self.count, self.rows * 32, -1)[:, :rows, :channels].contiguous()
        return result[0] if self.count == 1 else result


class _Heads(torch.nn.Module):
    def __init__(self, device):
        super().__init__()
        self.device = device

    def forward(self, q, kt, v, keep):
        if keep.dtype != torch.bool:
            visible = keep == 0
            torch._assert_async((visible | (keep <= torch.finfo(keep.dtype).min)).all(), "expected a zero or masked key")
            keep = visible
        keep = keep.expand(*q.shape[:-1], kt.shape[-1])
        count = self.device.count
        queries = q.reshape(-1, *q.shape[-2:]) if count == 1 else q.reshape(-1, count, *q.shape[-2:])
        shared = (x.reshape(-1, *x.shape[-2:])[::count] for x in (kt, v, keep))
        results = [self.device.unpack(self.device(*self.device.pack(*args)))
                   for args in zip(queries, *shared, strict=True)]
        return torch.stack(results).reshape(*q.shape[:-1], v.shape[-1]).to(q.dtype)


def _repeated_heads(node):
    """Prove that an expand followed by a reshape repeats each head in adjacent positions."""
    aten = torch.ops.aten
    rank = node.meta["val"].ndim
    axis = rank - 3
    while axis >= 0:
        if sum(u.target != aten._assert_tensor_metadata.default for u in node.users) != 1:
            return 1
        if node.target == aten.permute.default:
            axis = node.args[1][axis] % rank
        elif node.target == aten.transpose.int:
            a, b = (dim % rank for dim in node.args[1:])
            axis = {a: b, b: a}.get(axis, axis)
        elif node.target in (aten.reshape.default, aten.view.default):
            source = node.args[0]
            if source.target != aten.expand.default:
                return 1
            shape = source.meta["val"].shape
            if len(shape) != rank + 1 or source.meta["val"].stride(axis + 1) != 0:
                return 1
            count = shape[axis + 1]
            merged = (*shape[:axis], shape[axis] * count, *shape[axis + 2:])
            return count if merged == node.meta["val"].shape else 1
        elif node.target != aten.to.dtype:
            return 1
        node = node.args[0]
    return 1


def _additive_mask(mask):
    """Only a causal or padding selector, never an arbitrary logit bias."""
    aten = torch.ops.aten
    while isinstance(mask, torch.fx.Node) and mask.target == aten.unsqueeze.default:
        mask = mask.args[0]
    if not isinstance(mask, torch.fx.Node) or mask.target != aten.where.self:
        return False
    _, visible, hidden = mask.args
    return (mask.meta["val"].dtype == torch.float32
            and isinstance(visible, torch.fx.Node) and visible.target == aten.zeros.default
            and isinstance(hidden, torch.fx.Node) and hidden.target == aten.full.default
            and hidden.args[1] in (torch.finfo(torch.float32).min, -math.inf))


def _match(model, pv, product, group):
    """Follow only private score edges. A role annotation alone cannot place an op."""
    aten = torch.ops.aten
    interior = []

    def authored(node, role, operation):
        if node is None or node.op != "call_module":
            return False
        site = node.meta.get("m2m_authored_annotation", {})
        return (site.get("role") == role and site.get("status") == "replaced"
                and site.get("quantization") == product.source
                and (role == "softmax" or node.kwargs.get("role") == role)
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
    # model2MLIR spells boolean SDPA with a zero result on fully hidden rows.
    peak = None
    if softmax is not None and softmax.target == aten.where.ScalarSelf:
        empty, fill, probabilities = softmax.args
        empty = private(empty)
        if fill != 0 or empty is None or empty.target != aten.eq.Scalar or empty.args[1] != -math.inf:
            return None
        peak = private(empty.args[0])
        if (peak is None or peak.target != aten.amax.default or len(peak.args) != 3
                or tuple(peak.args[1]) != (-1,) or peak.args[2] is not True):
            return None
        softmax = private(probabilities)
    if (not authored(softmax, "softmax", tree_softmax)
            or softmax.args[1] not in (-1, softmax.meta["val"].ndim - 1)):
        return None
    select = softmax.args[0] if peak is not None else private(softmax.args[0])
    if select is None:
        return None
    if peak is not None:
        if (select.target != aten.masked_fill.Scalar or select.args[2] != -math.inf
                or peak.args[0] is not select or set(select.users) != {peak, softmax}):
            return None
        interior.append(select)
        scores = select.args[0]
        inverse = private(select.args[1])
        if inverse is None or inverse.target != aten.logical_not.default:
            return None
        keep = inverse.args[0]
        if keep.meta["val"].dtype != torch.bool:
            return None
    elif select.target == aten.where.ScalarOther:
        keep, scores, masked = select.args
        if keep.meta["val"].dtype != torch.bool or masked not in (torch.finfo(torch.float32).min, -math.inf):
            return None
    elif select.target == aten.add.Tensor and select.kwargs.get("alpha", 1) == 1 and _additive_mask(select.args[1]):
        scores, keep = select.args
    else:
        return None
    scaled = private(scores)
    if scaled is None or scaled.target not in (aten.mul.Tensor, aten.mul_.Tensor):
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
    batch = q.meta["val"].shape[:-2]
    if batch != v.meta["val"].shape[:-2] or batch != kt.meta["val"].shape[:-2]:
        return None
    shape = (*q.meta["val"].shape[-2:], *v.meta["val"].shape[-2:])
    mask = keep.meta["val"]
    if softmax.meta["val"].shape != qk.meta["val"].shape:
        return None
    count = 1
    if group and batch and (mask.ndim < 3 or mask.shape[-3] == 1):
        count = math.gcd(_repeated_heads(kt), _repeated_heads(v))
    device = PackedHead(product, shape, scale, count, zero_empty_rows=peak is not None)
    device.source_sites = tuple(n.meta["m2m_authored_annotation"]["site"] for n in (qk, softmax, pv))
    return device, (q, kt, v, keep), interior


def outline_attention(model, product, *, group=False):
    """Keep host producers and consumers in place. Return the per-head device modules."""
    if (product.source.get("softmax") != "bf16_tree32_q12" or type(product.source["probability"]) is not int
            or (product.m, product.n, product.k) != (32, 32, 32)):
        return []
    devices = []
    graph = model.graph
    for node in list(graph.nodes):
        match = _match(model, node, product, group)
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
