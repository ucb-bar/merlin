"""Derive compact residual joins from matching branches in application FX graphs."""

from collections import Counter
from math import prod

from merlin.common.digest import canonical_sha256, sha256_file
from merlin.contracts.numerics.arithmetic import bounded_signed_dot


def residual_sites(export):
    """Find same-shape float joins followed by ReLU, with one integer dot branch.

    Follow the activation input of layout, scale and bias operations. Stop at
    any other operator. A channel bias alone is not a residual connection.
    """
    import torch

    aten = torch.ops.aten
    adds = (aten.add.Tensor, aten.add_.Tensor)
    relus = (aten.relu.default, aten.relu_.default)
    derived = (aten.reshape.default, aten.view.default, aten.permute.default,
               aten._to_copy.default, aten.to.dtype, aten.mul.Tensor)

    def tensor(node):
        if isinstance(node, torch.fx.Node):
            return node.meta.get("val")

    def dot_shape(node):
        while isinstance(node, torch.fx.Node) and node.op == "call_function":
            if node.target == aten._int_mm.default:
                lhs, rhs = (tensor(x) for x in node.args)
                if all(isinstance(x, torch.Tensor) and x.dtype == torch.int8 and x.ndim == 2
                       for x in (lhs, rhs)) and lhs.shape[1] == rhs.shape[0]:
                    return lhs.shape[0], lhs.shape[1], rhs.shape[1]
                break
            if node.target in adds:
                bias = tensor(node.args[1])
                if not isinstance(bias, torch.Tensor) or bias.numel() >= tensor(node).numel():
                    break
            elif node.target not in derived:
                break
            node = node.args[0]

    for node in export.graph.nodes:
        if (node.target not in adds or node.kwargs.get("alpha", 1) != 1
                or not any(user.target in relus for user in node.users)):
            continue
        left, right = node.args[:2]
        a, b = tensor(left), tensor(right)
        if (left is right or not all(isinstance(x, torch.Tensor) and x.dtype == torch.float32
                                    for x in (a, b)) or a.shape != b.shape):
            continue
        shape = dot_shape(left) or dot_shape(right)
        if (shape and all(type(x) is int and x > 0 for x in shape)
                and shape[0] * shape[2] == prod(a.shape)):
            yield shape


def _sources(report):
    import json
    import torch
    from merlin.common.paths import repo_root

    for app in report["captures"]:
        for phase in app["phases"]:
            ops = phase.get("aten_overloads", {})
            if not ({"aten.add.Tensor", "aten.add_.Tensor"} & ops.keys()
                    and {"aten.relu.default", "aten.relu_.default"} & ops.keys()):
                continue
            root = repo_root() / app["bundle"]
            manifest = root / "bundle.json"
            if sha256_file(manifest) != app["bundle_sha256"]:
                raise ValueError("changed residual application manifest")
            entry = next(p for p in json.loads(manifest.read_text())["programs"] if p["name"] == phase["program"])
            filename = next((f for f in ("source.pt2", "program.pt2") if f in entry["files"]), None)
            if not filename:
                continue
            path = root / entry["dir"] / filename
            digest = sha256_file(path)
            if digest != entry["files"][filename]["sha256"]:
                raise ValueError("changed residual application export")
            import torch.ao.quantization.fx._decomposed  # noqa: F401  register quantized_decomposed for export.load

            sites = Counter(residual_sites(torch.export.load(path)))
            for shape, count in sorted(sites.items()):
                yield shape, {
                    "application": app["application"], "phase": phase["phase"],
                    "occurrences": count * phase["invocations"], "source_sha256": digest,
                    "site_group": canonical_sha256([digest, phase["phase"], shape]),
                    "source_mkn": list(shape),
                }


def capture_residuals(design, report, mapping, tile, bounds, capture, development):
    """Exercise a scaled projection plus an independent skip on a common integer grid.

    Only the join topology and geometry come from FX. The explicit power-of-two
    readout is a synthetic numerical contract, not an inference about calibration.
    """
    import torch

    class Residual(torch.nn.Module):
        def __init__(self, scale):
            super().__init__()
            self.scale = scale

        def forward(self, x, weight, skip):
            dot = torch.ops.aten._int_mm.default(x, weight)
            branch = (dot.float() * self.scale).round().clamp(*bounds).to(torch.int8)
            return (branch.int() + skip.int()).clamp(0, bounds[1]).to(torch.int8)

    sources = {}
    for (rows, depth, columns), source in _sources(report):
        if not bounded_signed_dot(design, mapping, depth):
            continue
        # Preserve the reduction. Bound output traffic and distinguish public
        # single-tile cases from scored multi-tile cases, including partial tiles.
        m = min(rows, tile[0] if development else 2 * tile[0] + 1)
        n = min(columns, tile[2] if development else 2 * tile[2])
        public = min(rows, tile[0]), min(columns, tile[2])
        if public == (min(rows, 2 * tile[0] + 1), min(columns, 2 * tile[2])):
            if rows < 2:
                continue
            m -= int(development)
        shift = (depth.bit_length() - 1) // 2 + (bounds[1] + 1).bit_length() - 1
        name = f"residual_{mapping}_{m}x{depth}x{n}_{source['site_group'][:10]}"
        capture("residual", name, Residual(2.0**-shift), [(m, depth), (depth, n), (m, n)], bounds)
        sources[name] = source | {"kind": "derived_scaled_residual", "shift": shift}
    return sources
