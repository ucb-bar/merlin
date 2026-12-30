"""Connected timing probes anchored to an observed, single-head FX dataflow."""

from merlin.common.digest import sha256_file
from merlin.contracts.numerics.arithmetic import bounded_signed_dot


def attention_geometry(export):
    """Only admit the precise mixed integer/float arithmetic this probe reproduces."""
    import torch

    aten = torch.ops.aten
    nodes = list(export.graph.nodes)
    args = [n for n in nodes if n.op == "placeholder"]
    if len(args) != 3 or any(
        n.meta["val"].dtype != torch.int8 or n.meta["val"].ndim != 2 for n in args
    ):
        return None
    q, key, v = args
    (m, k), (s, depth), (length, n) = [tuple(a.meta["val"].shape) for a in args]
    if depth != k or s != length:
        return None

    def match(node, target):
        return (
            isinstance(node, torch.fx.Node)
            and node.target == target
            and not node.kwargs
        )

    values = nodes[-1].args[0]
    if not isinstance(values, (tuple, list)) or len(values) != 1:
        return None
    out = values[0]
    if not match(out, aten.matmul.default):
        return None
    softmax, value = out.args
    if not match(value, aten.to.dtype) or value.args != (v, torch.float32):
        return None
    if not match(softmax, aten.softmax.int) or softmax.args[1:] != (-1,):
        return None
    scale = softmax.args[0]
    if not match(scale, aten.mul.Tensor) or type(scale.args[1]) is not float:
        return None
    convert = scale.args[0]
    if not match(convert, aten.to.dtype) or convert.args[1:] != (torch.float32,):
        return None
    dot = convert.args[0]
    if not match(dot, aten._int_mm.default) or dot.args[0] != q:
        return None
    transpose = dot.args[1]
    if not match(transpose, aten.transpose.int) or transpose.args not in (
        (key, -1, -2),
        (key, -2, -1),
    ):
        return None
    return (m, k, s, n), scale.args[1]


def connected_sources(report):
    """Pin both manifest and export before loading an authored development program."""
    import json
    import torch
    from merlin.common.paths import repo_root

    for app in report["captures"]:
        for phase in app["phases"]:
            if (
                not phase.get("aten_overloads", {}).get("aten.softmax.int")
                or not phase["contractions"]
            ):
                continue
            root = repo_root() / app["bundle"]
            manifest = root / "bundle.json"
            if sha256_file(manifest) != app["bundle_sha256"]:
                raise ValueError("changed application manifest")
            entry = next(
                p
                for p in json.loads(manifest.read_text())["programs"]
                if p["name"] == phase["program"]
            )
            if "program.pt2" not in entry["files"] or len(entry["arguments"]) != 3:
                continue
            path = root / entry["dir"] / "program.pt2"
            if sha256_file(path) != entry["files"][path.name]["sha256"]:
                raise ValueError("changed application export")
            geometry = attention_geometry(torch.export.load(path))
            if geometry:
                yield (
                    geometry,
                    {
                        "application": app["application"],
                        "phase": phase["phase"],
                        "occurrences": phase["invocations"],
                        "source_sha256": sha256_file(path),
                    },
                )


def dense_softmax_witness(length, bounds):
    """Can a uniform row and every partial weighted INT8 sum be exact in FP32?"""
    return (length > 1 and length.bit_count() == 1
            and length * max(map(abs, bounds)) <= 1 << 24)


def capture_blocks(design, report, mapping, tile, bounds, capture, development):
    import torch

    dot = torch.ops.aten._int_mm.default

    class Attention(torch.nn.Module):
        def __init__(self, scale):
            super().__init__()
            self.scale = scale

        def forward(self, query, key, value):
            scores = dot(query, key.transpose(-1, -2)).float() * self.scale
            return torch.softmax(scores, -1) @ value.float()

    class GroupedAttention(torch.nn.Module):
        """Independent queries per KV head. Expose the shared transpose in FX."""

        def __init__(self, scale, groups, fanout):
            super().__init__()
            self.scale, self.groups, self.fanout = scale, groups, fanout

        def forward(self, *args):
            keys = tuple(key.transpose(-1, -2) for key in args[:self.groups])
            values = args[self.groups:2 * self.groups]
            queries = args[2 * self.groups:]
            scores = tuple(dot(query, keys[i // self.fanout]) for i, query in enumerate(queries))
            return tuple(
                torch.softmax(score.float() * self.scale, -1) @ values[i // self.fanout].float()
                for i, score in enumerate(scores)
            )

    class Connected(torch.nn.Module):
        def __init__(self, shift, observe):
            super().__init__()
            self.scale = 2.0**-shift
            self.observe = observe

        def forward(self, x, weight, value):
            hidden = (
                (dot(x, weight).float() * self.scale)
                .round()
                .clamp(*bounds)
                .to(torch.int8)
            )
            output = dot(hidden, value)
            return (hidden, output) if self.observe else output

    sources = {}
    for ((rows, k, s, n), scale), source in connected_sources(report):
        if not bounded_signed_dot(design, mapping, k):
            continue
        # Keep the application geometry for evaluation. Vary query count only in development.
        m = (
            min(tile[0], rows - 1)
            if development and rows > 1
            else rows + int(development)
        )
        suffix = f"{mapping}_{m}x{k}x{s}x{n}_{source['source_sha256'][:10]}"
        def attention(name, model, shapes, keys, metadata):
            # Full-range integer dots can underflow almost every softmax entry.
            # Repeating each head's key rows gives equal logits for every query.
            # Keep queries and values independent and the exported graph unchanged.
            capture("attention", name, model, shapes, bounds)
            sources[name] = source | metadata | {"scale": scale, "inputs": "full_range"}
            if dense_softmax_witness(s, bounds):
                dense = name + "_uniform"
                capture("attention", dense, model, shapes, bounds, repeated_rows=keys, paired_with=name)
                sources[dense] = source | metadata | {
                    "scale": scale, "inputs": "equal_key_rows", "nonzeros_per_row": s, "paired_with": name,
                }

        attention("attention_" + suffix, Attention(scale), [(m, k), (s, k), (s, n)],
                  (1,), {"kind": "mixed_attention"})
        # A derived stress test. Two distinct keys and two readers per key
        # are the minimum that distinguish row stacking from batched stacks.
        # Change both query length and fan-out on the evaluation panel.
        groups, fanout = 2, 2 if development else 3
        if "rhs" in design.software["mappings"][mapping].get("retained_inputs", ()):
            name = f"grouped_attention_{groups}x{fanout}_{suffix}"
            shapes = [(s, k)] * groups + [(s, n)] * groups + [(m, k)] * (groups * fanout)
            attention(name, GroupedAttention(scale, groups, fanout), shapes, range(groups), {
                "kind": "derived_grouped_attention",
                "groups": groups, "queries_per_group": fanout,
            })
        if not bounded_signed_dot(design, mapping, s):
            continue
        # A separate numerical contract, never a substitution for float softmax.
        # Normalize by operand range and sqrt(K) to exercise non-saturated outputs.
        shift = (k.bit_length() - 1) // 2 + (bounds[1] + 1).bit_length() - 1
        for observe in (False, True):
            name = ("observed_" if observe else "connected_") + suffix
            capture(
                "connected",
                name,
                Connected(shift, observe),
                [(m, k), (k, s), (s, n)],
                bounds,
            )
            sources[name] = source | {
                "kind": "scaled_chain_probe",
                "shift": shift,
                "observe": observe,
            }
    return sources
