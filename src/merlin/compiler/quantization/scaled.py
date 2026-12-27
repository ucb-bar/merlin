"""Authored FP8 products with power-of-two scales and rounded K continuations."""

import itertools
import math
import operator
from collections import Counter
from functools import cache

import torch
from m2m.contract_tile import register_implementation, tile
from m2m.quantize.authored import AuthoredQuantizer, AuthoredRule
from m2m.quantize.recipe import spell_attention
from torch.nn.functional import pad
from torchao.float8.float8_utils import to_fp8_saturated

from merlin.common.digest import canonical_sha256, sha256_bytes
from merlin.contracts.numerics.anchored import anchored_tile

from .dataflow import attention_products


@cache
def _tile_functions(m, n, k):
    # Several sites can share a contract. model2MLIR registers the pair once.
    def evaluate(lhs, rhs, seed=None):
        def bits(x):
            return x.contiguous().view(torch.uint8).numpy().tobytes()

        initial = () if seed is None else (bits(seed),)
        raw = anchored_tile(bits(lhs), bits(rhs), *initial, m=m, n=n, k=k)
        return torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).view(m, n)

    def shape(lhs, rhs, seed=None):
        return lhs.new_empty((m, n), dtype=torch.bfloat16)

    return evaluate, shape


def _bound(value, interval, label):
    lo, hi = interval
    if isinstance(value, torch.Tensor):
        torch._assert_async(((value >= lo) & (value <= hi)).all(), label)
    elif not lo <= value <= hi:
        raise ValueError(label)


def _power(shift):
    return torch.exp2(shift) if isinstance(shift, torch.Tensor) else 2.0 ** shift


def _reduce(identity, pairs):
    """Preserve the BF16 readout at each K boundary, including the last."""
    partial = None
    for lhs, rhs in pairs:
        partial = tile(lhs, rhs, *identity, partial)
    return partial


def _column(factor, width):
    # Even cancellation at the finest product step must leave a normal BF16 or zero.
    fp8 = torch.finfo(torch.float8_e4m3fn)
    minimum = torch.finfo(torch.bfloat16).tiny / (fp8.tiny * fp8.eps) ** 2
    _bound(factor, (minimum, 1.), "expected normal, non-increasing scale factors")
    return torch.as_tensor(factor, dtype=torch.bfloat16).reshape(1).expand(width).contiguous()


def _digest(tensor):
    # An expanded scalar can be contiguous with stride zero. Give the
    # byte view its own unit-stride dimension, even for a single value.
    data = tensor.detach().contiguous().unsqueeze(-1).view(torch.uint8).numpy()
    return canonical_sha256([str(tensor.dtype), list(tensor.shape), sha256_bytes(data)])


def _pack(value, shift):
    """Round BF16 before the E4M3 cast. A carry can reach the first normal."""
    x = value.bfloat16().float()
    torch._assert_async(torch.isfinite(x).all(), "scaled operands require finite BF16 inputs")
    scaled = x * _power(-shift)
    fp8 = torch.finfo(torch.float8_e4m3fn)
    threshold = fp8.tiny * (1.0 - fp8.eps / 4)
    keep = (x.abs() >= torch.finfo(torch.bfloat16).tiny) & (scaled.abs() >= threshold)
    return to_fp8_saturated(torch.where(keep, scaled, torch.zeros_like(scaled)), torch.float8_e4m3fn)


def _chop(x):
    """Truncate a binary32 intermediate to its high BF16 word."""
    return (x.contiguous().view(torch.int32) & -65536).view(torch.float32)


def _exp_q12(x):
    """Interpolate 32 Q16 exp2 intervals for a nonpositive BF16 input."""
    # Multiply in Q12. A BF16 significand times 5909 fits exactly in FP32.
    q = torch.floor(-torch.floor(-x * 4096) * (5909 / 4096))
    exponent = torch.floor(q / 4096)
    fraction = q - exponent * 4096
    index = torch.floor(fraction / 128)
    lo = torch.round(torch.exp2(index / 32) * 65536)
    hi = torch.round(torch.exp2((index + 1) / 32) * 65536).clamp(max=131071)
    value = lo + torch.floor((hi - lo) * (fraction - index * 128) / 128)
    return (value * torch.exp2(exponent - 16)).bfloat16().float()


def tree_softmax(scores, dim, dtype=None):
    """bf16_tree32_q12 on the last attention axis, before the PV operand cast."""
    if dim not in (-1, scores.ndim - 1) or scores.shape[-1] > 65536:
        raise ValueError("expected a final attention axis of at most 65536 keys")
    # aten._softmax passes half_to_float instead of a dtype.
    if isinstance(dtype, bool):
        dtype = torch.float32 if dtype else scores.dtype
    x = scores.bfloat16().float()
    masked = scores <= torch.finfo(scores.dtype).min
    torch._assert_async(torch.where(masked, 0., x).abs().le(32).all(), "expected masked or bounded attention scores")
    maximum = torch.where(masked, -torch.inf, x).amax(-1, keepdim=True)
    centered = torch.where(masked, 0., _chop(x - maximum))
    exp = torch.where(masked, 0., _exp_q12(centered))
    # Round once per balanced FP32 tree, then truncate each BF16 panel addition.
    sums = pad(exp, (0, -x.shape[-1] % 32)).reshape(*x.shape[:-1], -1, 32)
    while sums.shape[-1] > 1:
        sums = sums[..., ::2] + sums[..., 1::2]
    panels = sums.bfloat16().float().unbind(-2)
    total = panels[0]
    for partial in panels[1:]:
        total = _chop(total + partial)
    # On [1, 65536] the high word of 1/total equals the Q16 reciprocal readout.
    inverse = _chop(torch.reciprocal(total.clamp(min=1)))
    return (exp * inverse).bfloat16().to(dtype or scores.dtype)


class ScaledProduct:
    """Use the same admitted E4M3 grid for calibration, weight search and export."""

    def __init__(self, unit, profile):
        recipe, policy = profile["recipe"], profile["policy"]
        self.source = recipe["quantization"]
        self.limit = policy["encoding"]["finite_max"]
        self.offset = math.floor(math.log2(self.limit))
        self.scale = policy["scale"]
        self.m, self.n, self.k = self.source["tile_mnk"]
        self.identity = unit, recipe["mapping"], recipe["design_sha256"], recipe["contract_sha256"]
        evaluate, shape = _tile_functions(self.m, self.n, self.k)
        register_implementation(*self.identity, evaluate, fake=shape)

    def exponent(self, value, rule):
        """Leave the reduction in the graph for live operands. Never take log2 of zero."""
        # Reduce K first. Each source reduction then spans one matrix dimension,
        # even for wide projections and long attention heads.
        rows = value.bfloat16().float().abs().amax(dim=-1, keepdim=True)
        peak = rows.amax(dim=-2, keepdim=True)
        magnitude = torch.where(peak == 0, torch.ones_like(peak), peak)
        exponent = torch.floor(torch.log2(magnitude)) - self.offset
        exponent = torch.where(peak == 0, torch.zeros_like(peak), exponent)
        if rule == "never_clip":
            exponent = torch.where(peak > self.limit * torch.exp2(exponent), exponent + 1., exponent)
        _bound(exponent, self.scale["exponent"], "expected finite BF16 with an in-range scale exponent")
        return exponent

    def weight_grid(self, weight, *, rows=None):
        """One exponent per panel of output channels, observed over the entire K dimension."""
        rule = self.source["weight_rule"]
        if not self.source["weight_rows"]:
            return self.exponent(weight, rule)
        rows = rows or self.n
        full = pad(weight, (0, 0, 0, -len(weight) % rows))
        return self.exponent(full.reshape(-1, rows, weight.shape[1]), rule).view(-1, 1)

    def round_weight(self, weight, shifts=None):
        """Quantize and decode at the chosen weight grid, including a short final panel."""
        if shifts is None:
            shifts = self.weight_grid(weight)
        scale = shifts.repeat_interleave(self.n, dim=0)[:len(weight)] if len(shifts) > 1 else shifts
        if weight.ndim == 1:
            scale = scale.flatten()
        return _pack(weight, scale).float() * torch.exp2(scale)

    def observe(self, activation, weight, *, weight_rows=None):
        if (not torch.isfinite(weight.bfloat16()).all()
                or activation is not None and not torch.isfinite(activation.bfloat16()).all()):
            raise ValueError("calibration requires finite BF16 inputs")
        a = None
        if not self.source["activation_rows"]:
            if activation is None:
                raise ValueError("static scaling requires finite activation samples")
            flat = activation.reshape(-1, activation.shape[-1])
            a = int(self.exponent(flat, self.source["activation_rule"]).item())
        w = tuple(int(s) for s in self.weight_grid(weight, rows=weight_rows).flatten().tolist())
        if a is not None:
            for s in w:
                _bound(a + s, self.scale["sum"], "paired exponent outside the numerical contract")
        return a, w

    def _panels(self, value, rows, shifts):
        full = pad(value, (0, -value.shape[1] % self.k, 0, -value.shape[0] % rows))
        for i in range(0, len(full), rows):
            group = full[i:i + rows]
            if shifts is None:
                shift = self.exponent(group, self.source["activation_rule"])
            else:
                shift = shifts[0] if len(shifts) == 1 else shifts[i // rows]
            packed = _pack(group, shift)
            yield shift, [packed[:, k:k + self.k].contiguous() for k in range(0, full.shape[1], self.k)]

    def _dot(self, left, right):
        a, x = left
        w, y = right
        shift = a + w
        _bound(shift, self.scale["sum"], "paired exponent outside the numerical contract")
        result = _reduce(self.identity, zip(x, y, strict=True))
        value = (result.float() * _power(shift)).bfloat16()
        normal = torch.isfinite(value) & (value.abs() >= torch.finfo(torch.bfloat16).tiny)
        torch._assert_async(torch.where(result == 0, value == 0, normal).all(),
                            "restoring the product requires finite normal BF16 or zero")
        return value

    def product(self, x, weight, activation, weights):
        shifts = (activation,) if isinstance(activation, (int, torch.Tensor)) else activation
        left = self._panels(x, self.m, shifts)
        right = list(self._panels(weight, self.n, weights))
        rows = [torch.cat([self._dot(a, b) for b in right], dim=1) for a in left]
        return torch.cat(rows, dim=0)[:len(x), :len(weight)].contiguous()

    def head(self, lhs, rhs, role):
        """Q, K and V are live over a whole head, independent of the weight policy."""
        rule = self.source["probability" if role == "pv" else "qkv"]
        a = rule if isinstance(rule, int) else self.exponent(lhs, rule)
        b = self.exponent(rhs, self.source["qkv"])
        return self.product(lhs, rhs.T, a, (b,))

    def linear(self, x, weight, bias=None, *, scales):
        flat = x.reshape(-1, x.shape[-1])
        value = self.product(flat, weight, *scales).reshape(*x.shape[:-1], len(weight)).to(x.dtype)
        return value if bias is None else value + bias

    def heads(self, lhs, rhs, *, role):
        """Quantize each batch/head independently and preserve the surrounding graph's dtype."""
        a, b = (x.reshape(-1, *x.shape[-2:]) for x in (lhs, rhs))
        heads = [self.head(a[i], b[i], role) for i in range(len(a))]
        return torch.stack(heads).reshape(*lhs.shape[:-1], rhs.shape[-1]).to(lhs.dtype)


def _arguments(node, count):
    if len(node.args) < count:
        return False
    for arg in node.args[:count]:
        x = arg.meta.get("val") if isinstance(arg, torch.fx.Node) else None
        if (not isinstance(x, torch.Tensor) or x.dtype not in (torch.float32, torch.bfloat16)
                or x.device.type != "cpu" or any(type(d) is not int or d < 1 for d in x.shape)):
            return False
    return True


class PackedProducts(torch.nn.Module):
    """A device call with shared operand panels and an optional scale per completed product."""

    def __init__(self, identity, chains, columns=(), *, source_sites=()):
        super().__init__()
        if not chains or not all(chains) or (columns and len(columns) != len(chains)):
            raise ValueError("expected nonempty products and at most one scale per result")
        self.identity = identity
        self.chains = tuple(tuple(chain) for chain in chains)
        self.columns = tuple(columns)
        self.source_sites = tuple(source_sites)

    def program_key(self):
        """The complete tile graph. Live panel bytes and multipliers are arguments."""
        return self.identity, self.chains, self.columns

    def windows(self, arguments, capacity):
        """Split only between outputs, retaining each full K chain and its scale."""
        a, w = self.chains[0][0]
        output = 2 * len(arguments[a]) * len(arguments[w])  # One BF16 tile.
        sizes = [output if x.ndim == 1 else x.nbytes for x in arguments]

        def window(start, stop, ports):
            indices = sorted(ports)
            local = {index: i for i, index in enumerate(indices)}
            chains = [[(local[a], local[w]) for a, w in chain] for chain in self.chains[start:stop]]
            columns = [local[i] for i in self.columns[start:stop]]
            part = PackedProducts(self.identity, chains, columns, source_sites=self.source_sites)
            return part, tuple(arguments[i] for i in indices)

        start = used = 0
        ports = set()
        for i, chain in enumerate(self.chains):
            inputs = {port for pair in chain for port in pair}
            if self.columns:
                inputs.add(self.columns[i])
            extra = output + sum(sizes[j] for j in inputs - ports)
            if used and used + extra > capacity:
                yield window(start, i, ports)
                start, used, ports = i, 0, set()
                extra = output + sum(sizes[j] for j in inputs)
            if extra > capacity:
                raise ValueError("one complete reduction exceeds the storage budget")
            used += extra
            ports.update(inputs)
        yield window(start, len(self.chains), ports) if start else (self, arguments)

    def forward(self, *args):
        outputs = []
        for i, chain in enumerate(self.chains):
            partial = _reduce(self.identity, ((args[a], args[w]) for a, w in chain))
            if self.columns:
                partial = (partial.float() * args[self.columns[i]].float()).bfloat16()
            outputs.append(partial)
        return tuple(outputs)


class _Linear(torch.nn.Module):
    """Keep bias and output views outside the packed, calibrated reduction."""

    def __init__(self, product, x, width, scales, sites):
        super().__init__()
        self.product = product
        rows = x.numel() // x.shape[-1]
        self.rows = (rows + product.m - 1) // product.m
        self.cols = (width + product.n - 1) // product.n
        depth = (x.shape[-1] + product.k - 1) // product.k
        start = (self.rows + self.cols) * depth
        # Pack each operand panel once. Scale columns follow the two operand grids.
        activation, shifts = scales
        chains, columns = [], []
        for i, j in itertools.product(range(self.rows), range(self.cols)):
            left, right = i * depth, (self.rows + j) * depth
            chains.append([(left + k, right + k) for k in range(depth)])
            a = i if activation is None else 0
            w = j if len(shifts) > 1 else 0
            columns.append(start + a * len(shifts) + w)
        self.device = PackedProducts(product.identity, chains, columns, source_sites=sites)

    def forward(self, x, weight, bias=None, *, scales):
        product = self.product
        flat = x.reshape(-1, x.shape[-1])
        activation, shifts = scales
        left = list(product._panels(flat, product.m, (activation,) if activation is not None else None))
        # Siblings share the activation. Pack stored weights in place, with each
        # projection's own calibrated exponents and no concatenated FP32 copy.
        weights = weight if isinstance(weight, tuple) else (weight,)
        right = []
        for w in weights:
            right.extend(product._panels(w, product.n, shifts[len(right):]))
        args = [panel for _, panels in left + right for panel in panels]
        for (a, _), w in itertools.product(left if activation is None else left[:1], shifts):
            _bound(a + w, product.scale["sum"], "paired exponent outside the numerical contract")
            args.append(_column(_power(a + w), product.n))
        grid = torch.stack(self.device(*args)).reshape(self.rows, self.cols, product.m, product.n)
        widths = [len(w) for w in weights]
        result = grid.transpose(1, 2).reshape(self.rows * product.m, -1)[:len(flat), :sum(widths)]
        value = result.reshape(*x.shape[:-1], -1).to(x.dtype)
        if isinstance(weight, tuple):
            return tuple(y.clone(memory_format=torch.contiguous_format) for y in value.split(widths, -1))
        value = value.contiguous()
        return value if bias is None else value + bias


def _projection_runs(nodes, product, capacity):
    """Only move a sibling across views. Account for one full resident group."""
    if type(capacity) is not int or capacity < 0:
        raise ValueError("expected a nonnegative projection storage budget in bytes")
    run = []
    width = 0
    for node in nodes:
        x, w = node.args[:2]
        channels = len(w.meta["val"])
        eligible = (capacity and len(node.args) == 2 and set(node.kwargs) == {"scales"}
                    and product.source["weight_rows"] == product.n
                    and channels % product.n == 0 and w.op == "get_attr")
        if run:
            first = run[0]
            cursor = run[-1].next
            while cursor.target in (torch.ops.aten.view.default, torch.ops.aten.reshape.default):
                cursor = cursor.next
            if (not eligible or cursor is not node or x is not first.args[0] or w >= first
                    or node.kwargs["scales"][0] != first.kwargs["scales"][0]):
                yield run
                run = []
                width = 0
        if not eligible:
            yield [node]
            continue
        # FP8 input grids, BF16 outputs and expanded BF16 scale columns.
        shape = x.meta["val"]
        rows = (shape.numel() // shape.shape[-1] + product.m - 1) // product.m
        depth = (shape.shape[-1] + product.k - 1) // product.k * product.k
        factors = rows if node.kwargs["scales"][0] is None else 1
        width += channels
        needed = (rows * product.m + width) * depth + 2 * (rows + factors) * product.m * width
        if run and needed > capacity:
            yield run
            run = []
            width = channels
        run.append(node)
    if run:
        yield run


def scaled_quantizer(unit, profile, inputs, samples, role):
    """Bind one calibrated logical product or observe individual model sites."""
    product = ScaledProduct(unit, profile)
    if samples is not None:
        if inputs is not None or role is not None:
            raise ValueError("choose model samples or a calibration operand pair")
        return ModelQuantizer(product, samples)
    if role not in (None, "conv", "qk", "pv"):
        raise ValueError("unknown logical product role")
    if not isinstance(inputs, (list, tuple)) or len(inputs) != 2:
        raise ValueError("the anchored quantizer requires a logical calibration operand pair")
    if product.source["weight_optimizer"] != "none":
        raise ValueError("weight optimization requires model calibration_samples with stored weights")
    lhs, rhs = (torch.as_tensor(x).detach() for x in inputs)
    # Static convolution observes the input peak before striding or unfolding.
    peak = role == "conv" and product.source["activation"] == "static" and rhs.ndim == 0
    if (any(x.device.type != "cpu" or x.dtype not in (torch.float32, torch.bfloat16)
            or not all(x.shape) for x in (lhs, rhs)) or lhs.ndim != 2
            or not peak and (rhs.ndim != 2 or lhs.shape[1] != rhs.shape[0])):
        raise ValueError("expected compatible rank-two logical CPU calibration operands")
    if role in ("qk", "pv"):
        activation, weights = None, None
    elif role == "conv":
        activation, weights = product.observe(rhs.view(1, 1) if peak else rhs.T, lhs, weight_rows=product.m)
    else:
        activation, weights = product.observe(lhs, rhs.T)

    def check(node):
        if not _arguments(node, 2) or len(node.args) != 2 or node.kwargs:
            return "expected two positional CPU FP32 or BF16 operands"
        a, b = (arg.meta["val"] for arg in node.args)
        if a.ndim != 2 or b.ndim != 2 or a.shape[1] != lhs.shape[1] or b.shape[0] != lhs.shape[1]:
            return "matmul must span the calibrated K dimension"
        if role in ("qk", "pv") and (a.shape != lhs.shape or b.shape != rhs.shape):
            return "attention scales require one complete head"
        weight, observed = (a, lhs) if role == "conv" else (b, rhs)
        if product.source["weight_rows"] and weight.shape != observed.shape:
            return "panel scales require the complete calibrated weight"
        if role == "conv" and activation is None and b.shape != rhs.shape:
            return "dynamic im2col scaling requires the complete activation"
        return None

    class Product(torch.nn.Module):
        def forward(self, lhs, rhs):
            if role == "conv":
                a = activation if activation is not None else product.exponent(rhs, product.source["activation_rule"])
                return product.product(lhs, rhs.T, weights, (a,))
            if role:
                return product.head(lhs, rhs, role)
            return product.product(lhs, rhs.T, activation, weights)

    class PairQuantizer(AuthoredQuantizer):
        def annotate(self, model):
            super().annotate(model)
            for node in model.graph.nodes:
                report = node.meta.get("m2m_authored_annotation")
                if report and report["status"] == "admitted":
                    report.update(role=role or "matmul", quantization=product.source,
                                  activation_exponent=activation, weight_exponents=weights,
                                  calibration_sha256=calibration)
            return model

    calibration = canonical_sha256([_digest(lhs), _digest(rhs)])
    rule = AuthoredRule(torch.ops.aten.matmul.default, Product(), check, ".".join(product.identity[:2]), torch.bfloat16)
    return PairQuantizer([rule])


class _Operation(torch.nn.Module):
    """An FX call_module keeps an authored method bound to its numerical contract."""

    def __init__(self, operation):
        super().__init__()
        self.operation = operation

    def forward(self, *args, **kwargs):
        return self.operation(*args, **kwargs)


def _linear(node):
    if not _arguments(node, 2) or node.args[1].op != "get_attr":
        return "scaled linear requires a stored CPU weight and FP32 or BF16 activations"
    if node.args[1].meta["val"].ndim != 2:
        return "scaled linear requires a matrix of output channels"
    return None


def _expanded_head(node):
    if not _arguments(node, 2) or node.meta.get("quantization_annotation") is not None:
        return False
    a, b = (arg.meta["val"] for arg in node.args[:2])
    return a.ndim >= 2 and b.ndim >= 2 and a.shape[:-2] == b.shape[:-2]


def _head(node):
    if "attention_role" not in node.meta:
        return "expected a QK and PV pair with expanded batch and head dimensions"
    return None


class ModelQuantizer(AuthoredQuantizer):
    """Attach calibration to each admitted site on model2MLIR's private FX copy."""

    def __init__(self, product, samples):
        aten = torch.ops.aten
        name = ".".join(product.identity[:2])
        rules = [AuthoredRule(aten.linear.default, _Operation(product.linear), _linear, name + ".linear")]
        for op in (aten.matmul.default, aten.bmm.default):
            rules.append(AuthoredRule(op, _Operation(product.heads), _head, name + ".attention"))
        if "softmax" in product.source:
            for op in (aten.softmax.int, aten._softmax.default):
                rules.append(AuthoredRule(op, _Operation(tree_softmax), _head, name + ".softmax"))
        super().__init__(rules)
        self.product = product
        self.samples = tuple(samples)

    def outline_attention(self, model, *, group=False):
        """Expose eligible device calls in the graph returned by the authored rewrite."""
        from .attention import outline_attention

        return outline_attention(model, self.product, group=group)

    def outline_linears(self, model, *, group_bytes=0):
        """Expose device calls on the calibrated graph without recalibrating it."""
        nodes = []
        for node in model.graph.nodes:
            site = node.meta.get("m2m_authored_annotation", {})
            if (node.op != "call_module" or site.get("status") != "replaced"
                    or site.get("quantization") != self.product.source
                    or getattr(model.get_submodule(node.target), "operation", None) != self.product.linear):
                continue
            scales = site["activation_exponent"], tuple(site["weight_exponents"])
            if node.kwargs.get("scales") != scales:
                raise ValueError("linear scales differ from the authored calibration")
            nodes.append(node)

        devices = []
        for run in list(_projection_runs(nodes, self.product, group_bytes)):
            first = run[0]
            x = first.args[0]
            weights = tuple(n.args[1] for n in run)
            scales = first.kwargs["scales"][0], tuple(s for n in run for s in n.kwargs["scales"][1])
            width = sum(len(w.meta["val"]) for w in weights)
            sites = [n.meta["m2m_authored_annotation"]["site"] for n in run]
            layer = _Linear(self.product, x.meta["val"], width, scales, sites)
            model.set_submodule(first.target, layer)
            devices.append(layer.device)
            if len(run) > 1:
                with model.graph.inserting_before(first):
                    call = model.graph.call_module(first.target, (x, weights), {"scales": scales})
                    for i, node in enumerate(run):
                        part = model.graph.call_function(operator.getitem, (call, i))
                        part.meta.update(node.meta)
                        node.replace_all_uses_with(part)
                for node in run:
                    model.graph.erase_node(node)
        if len(devices) != len(nodes):
            model.graph.lint()
            model.delete_all_unused_submodules()
            model.recompile()
        return devices

    def annotate(self, model):
        # Use the same math decomposition for fused and explicit attention.
        for row in spell_attention(model):
            if row["status"] == "kept":
                raise ValueError(f"{row['node']}: cannot decompose attention with {row['why']}")
        roles = attention_products(model.graph, admit=_expanded_head, include_softmax="softmax" in self.product.source)
        for node, role in roles.items():
            node.meta["attention_role"] = role
        return super().annotate(model)

    def _materialize(self, model):
        # AuthoredRule selects an overload. Supply per-site constants only
        # after validation and calibration of the original ATen arguments.
        sites = [n for n in model.graph.nodes if n.meta.get("m2m_authored_annotation", {}).get("status") == "admitted"]
        linears = [n for n in sites if n.target == torch.ops.aten.linear.default]
        if linears:
            _calibrate(model, linears, self.samples, self.product)
        elif self.product.source["weight_optimizer"] != "none":
            raise ValueError("weight optimization needs a stored linear weight")
        for node in sites:
            if "attention_role" in node.meta:
                if node.meta["attention_role"] != "softmax":
                    node.kwargs = {"role": node.meta["attention_role"]}
                node.meta["m2m_authored_annotation"].update(role=node.meta["attention_role"],
                                                          quantization=self.product.source)
        return super()._materialize(model)


def _statistics(model, edges, samples, *, covariance):
    """Keep one set of statistics per input shared by any number of projections."""
    stats = {edge: {} for edge in edges}

    class Observe(torch.fx.Interpreter):
        def run_node(self, node):
            value = super().run_node(node)
            if node in stats:
                x = value.reshape(-1, value.shape[-1]).float()
                row = stats[node]
                peak = x.bfloat16().abs().amax().reshape(1, 1)
                if not torch.isfinite(peak).all():
                    raise ValueError(f"{node.name}: calibration requires finite BF16 inputs")
                row["peak"] = torch.maximum(row.get("peak", peak), peak)
                if covariance:
                    if "gram" not in row:
                        row.update(gram=x.new_zeros((x.shape[1], x.shape[1])),
                                   magnitude=x.new_zeros(x.shape[1]), rows=0)
                    row["gram"].addmm_(x.T, x)
                    row["magnitude"] += x.abs().sum(0)
                    row["rows"] += len(x)
            return value

    observer = Observe(model)
    for sample in samples:
        observer.run(*(x.clone() for x in sample))
    if covariance:
        for node, row in stats.items():
            gram = row["gram"]
            if not torch.isfinite(gram).all() or not torch.allclose(gram, gram.T):
                raise ValueError(f"{node.name}: calibration requires a finite symmetric Gram matrix")
    return stats


def _stored(model, node):
    path, _, name = node.target.rpartition(".")
    return getattr(model.get_submodule(path), name)


def _replace(model, node, value):
    # torch.export copies the graph but shares the original parameter storage.
    path, _, name = node.target.rpartition(".")
    module = model.get_submodule(path)
    original = getattr(module, name)
    value = value.to(original.dtype)
    if not torch.isfinite(value.bfloat16()).all():
        raise ValueError(f"{node.target}: optimized weights exceed the finite BF16 domain")
    if isinstance(original, torch.nn.Parameter):
        value = torch.nn.Parameter(value, requires_grad=False)
    setattr(module, name, value)


def _unshared(model):
    # Tied parameters may have different FX names but share storage.
    storage = {}
    for arg in model.graph.nodes:
        if arg.op == "get_attr" and isinstance(value := _stored(model, arg), torch.Tensor):
            storage[arg] = value.untyped_storage().data_ptr()
    uses = Counter(storage.values())
    return {arg for arg, ptr in storage.items() if uses[ptr] == 1 and len(arg.users) == 1}


def _producer(edge, sites):
    """Find parameters that can divide exactly one producer by a channel scale."""
    # Export can put a redundant cast between a norm and its projections.
    # A metadata check observes no values, but a residual would see the fold.
    shared = len(edge.users) > 1
    if edge.target == torch.ops.aten.to.dtype:
        src = edge.args[0]
        readers = [n for n in src.users if n.target != torch.ops.aten._assert_tensor_metadata.default]
        if readers != [edge] or src.meta["val"].dtype != edge.meta["val"].dtype:
            return None, ()
        edge = src
    if edge.kwargs.get("bias") is not None:
        return None, ()
    if edge in sites:
        return edge, edge.args[1:]
    if edge.target == torch.ops.aten.layer_norm.default and len(edge.args) >= 3 and len(edge.args[1]) == 1:
        return edge, edge.args[2:4]
    if edge.target == torch.ops.aten.mul.Tensor and edge.args[0] is not edge.args[1]:
        # A gated projection or an explicit per-channel norm multiplier.
        for arg in edge.all_input_nodes:
            if len(arg.users) != 1:
                continue
            if arg in sites and arg.kwargs.get("bias") is None and arg.meta["val"].shape == edge.meta["val"].shape:
                return arg, arg.args[1:]
            if (shared and arg.op == "get_attr" and arg.meta["val"].is_floating_point()
                    and arg.meta["val"].shape == edge.meta["val"].shape[-1:]):
                return arg, (arg,)
    return None, ()


def _fold(model, sites, stats, unshared, round_weight):
    """A change to a producer must be compensated at every use of its output."""
    from .weights import awq

    for edge, row in stats.items():
        if any(user not in sites or user.args[0] is not edge or edge in user.args[1:] for user in edge.users):
            continue
        source, attrs = _producer(edge, sites)
        if not attrs or attrs[0] is None or any(arg not in unshared for arg in attrs if arg is not None):
            continue
        weights = [_stored(model, site.args[1]) for site in edge.users]
        scale, alpha = awq(weights, row["gram"], row["magnitude"] / row["rows"], round_weight)
        for attr in attrs:
            if attr is not None:
                value = _stored(model, attr)
                divisor = scale[:, None] if value.ndim == 2 else scale
                _replace(model, attr, value.float() / divisor)
        row["scale"] = scale
        for site, weight in zip(edge.users, weights, strict=True):
            _replace(model, site.args[1], weight.float() * scale)
            site.meta["m2m_authored_annotation"]["awq"] = {"producer": source.name, "alpha": alpha,
                                                          "scale_sha256": _digest(scale)}


@torch.no_grad()
def _calibrate(model, sites, samples, product):
    """Optimize on the original statistics, then observe static inputs after folding."""
    from .weights import gptq

    method = product.source["weight_optimizer"]
    static = product.source["activation"] == "static"
    if (static or method != "none") and not samples:
        raise ValueError("the selected recipe requires calibration samples")
    if any(not isinstance(xs, tuple) or any(not isinstance(x, torch.Tensor) or x.device.type != "cpu" for x in xs)
           for xs in samples):
        raise ValueError("calibration_samples must contain tuples of CPU input tensors")
    calibration = canonical_sha256([[_digest(x) for x in xs] for xs in samples])
    edges = dict.fromkeys(site.args[0] for site in sites)
    unshared = _unshared(model) if method != "none" else set()
    if method != "none" and any(site.args[1] not in unshared for site in sites):
        raise ValueError("weight optimization requires unshared stored linear weights")
    for node in sites:
        node.meta["m2m_authored_annotation"].update(calibration_sha256=calibration,
                                                  source_weight_sha256=_digest(_stored(model, node.args[1])))
    stats = _statistics(model, edges, samples if static or method != "none" else (), covariance=method != "none")
    peaks = stats
    if method in ("awq", "awq_gptq"):
        _fold(model, set(sites), stats, unshared, product.round_weight)
        if static:
            peaks = _statistics(model, edges, samples, covariance=False)
    for node in sites:
        edge, attr = node.args[:2]
        weight = _stored(model, attr)
        activation, shifts = product.observe(peaks[edge].get("peak"), weight)
        if method in ("gptq", "awq_gptq"):
            row = stats[edge]
            gram = row["gram"]
            if "scale" in row:
                inverse = row["scale"].double().reciprocal()
                gram = gram.double() * inverse * inverse[:, None]
            grid = product.weight_grid(weight)
            corrected = gptq(weight, gram, lambda column, grid=grid: product.round_weight(column, grid))
            if not torch.equal(product.round_weight(corrected, grid), corrected.float()):
                raise ValueError("GPTQ did not preserve its pinned weight grid")
            _replace(model, attr, corrected)
        node.kwargs = {**node.kwargs, "scales": (activation, shifts)}
        node.meta["m2m_authored_annotation"].update(
            activation_exponent=activation, weight_exponents=list(shifts), quantization=product.source,
            weight_sha256=_digest(_stored(model, attr)),
        )
