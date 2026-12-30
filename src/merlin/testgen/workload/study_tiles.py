"""Export full-depth matrix panels using the design's FP8 tile contracts."""

import json
from math import prod

from merlin.api import load_bundle
from merlin.common import cache
from merlin.common.digest import sha256_file, write_pretty_json
from merlin.compiler.interface.tiles import RECIPE_SET, reference_recipe
from merlin.contracts.dialects.virtual import is_anchored, virtual_tile_signatures
from merlin.testgen.workload.contraction_tiles import export_tile_case
from merlin.testgen.workload.study_geometry import fits_probe, rectifier, returns_seed, seeded_probes, tile_grid
from merlin.testgen.workload.study_quantization import _logical_inputs
from merlin.testgen.workload.tile_references import anchored_fp8_tile, ordered_fp8_tile, reference_source, register_tile


def _product(design, mapping, signature, shape, key):
    """Quantize once before splitting either operand. Check the complete padded output grid."""
    import torch
    from torch.nn import functional as F

    from merlin.compiler.quantization.anchored import CalibratedMatmul
    from merlin.compiler.quantization.torchao import FloatingTileQuantization

    m, n, k = signature.mnk
    rows, depth, columns = shape
    left, right = _logical_inputs(shape, key)
    if depth > 2 * k:
        # BF16 rounds 256 + 1 to 256 before the third window cancels the partial.
        left[0] = right[:, 0] = 0
        left[0, :3 * k:k] = 16
        right[:3 * k:k, 0] = (16, 1 / 16, -16)
    a = F.pad(torch.from_numpy(left), (0, 0, 0, -rows % m))
    b = F.pad(torch.from_numpy(right), (0, -columns % n))
    if is_anchored(design, mapping):
        lhs, rhs = CalibratedMatmul(design, mapping, a, b).pack(a, b)
        result = None
        for activation, weight in zip(lhs.split(k, 1), rhs.split(k, 1), strict=True):
            result = anchored_fp8_tile(activation, weight, result)
    else:
        encoder = FloatingTileQuantization(design, mapping)
        lhs, rhs = encoder.encode(F.pad(a, (0, -depth % k)), F.pad(b, (0, 0, 0, -depth % k)))
        result = ordered_fp8_tile(lhs, rhs)
    outputs = [block.contiguous().view(torch.uint16).numpy()
               for row in result.split(m) for block in row.split(n, 1)]
    return lhs, rhs, outputs


def _rectify(value):
    import torch

    return torch.relu(value)


def _handoff(design, name, folder, identity, mapping, consumer, lhs, rhs, outputs):
    """Keep the intermediate observable even when the next product consumes it as a seed."""
    import numpy as np
    import torch
    from m2m.contract_tile import tile

    from merlin.contracts.numerics.elementwise import unary_words

    class Handoff(torch.nn.Module):
        def forward(self, left, weight, next_left=None):
            hidden = _rectify(tile(left, weight, *identity))
            if next_left is None:
                return hidden
            return hidden, tile(next_left, weight, *identity, hidden)

    rule = design.software["elementwise_mappings"][consumer]["semantics"]
    words = unary_words(design.numerics, design.numerics["elementwise"][rule])
    hidden = np.frombuffer(words, dtype="<u2")[outputs[0]]
    first, *rest = lhs.split(len(hidden))
    operands, goldens = (first, rhs, *rest), [hidden]
    if rest:
        second, = rest
        evaluate = anchored_fp8_tile if is_anchored(design, mapping) else ordered_fp8_tile
        result = evaluate(second, rhs, torch.from_numpy(hidden).view(torch.bfloat16))
        goldens.append(result.view(torch.uint16).numpy())
    folder.mkdir(parents=True)
    torch.export.save(torch.export.export(Handoff().eval(), operands), folder / "program.pt2")
    return name, folder, operands, goldens


def _build(design, cases, root, seed, consumers):
    from merlin.testgen.workload.pytorch_corpus import package_cases

    signatures = virtual_tile_signatures(design)
    recipes, references, identities = [], [], {}
    for mapping in sorted({mapping for mapping, _ in cases.values()}):
        m, n, _ = signatures[mapping].mnk
        kind = "anchored_fp8_bf16" if is_anchored(design, mapping) else "ordered_fp8_bf16"
        recipe = reference_recipe(design, mapping)
        reference = {"kind": kind, "unit": design.name, "mapping": mapping, "output_shape": [m, n]}
        identities[mapping] = register_tile(recipe, reference)
        recipes.append(recipe)
        references.append(reference)

    def windows(operand, height, k):
        return tuple(part.contiguous() for row in operand.split(height) for part in row.split(k, 1))

    exports = []
    for key, (mapping, shape) in cases.items():
        signature = signatures[mapping]
        m, n, k = signature.mnk
        name = "perf_" + key.replace(":", "_")
        folder = root / "sources" / name
        consumer = consumers.get(key)
        continued = consumer and returns_seed(design, mapping, consumer)
        lhs, rhs, outputs = _product(design, mapping, signature, (2 * m, k, n) if continued else shape, [seed, key])
        if consumer:
            exports.append(_handoff(design, name, folder, identities[mapping], mapping, consumer, lhs, rhs, outputs))
            continue
        # Bind each source window once. Sharing is by position, never by comparing values.
        left, right = windows(lhs, m, k), windows(rhs, n, k)
        depth = lhs.shape[1] // k
        calls = [(i, len(left) + j) for i in range(0, len(left), depth) for j in range(0, len(right), depth)]
        exports.append(export_tile_case(name, folder, identities[mapping], left + right, outputs,
                                        calls=calls, depth=depth))
    recipe = recipes[0] if len(recipes) == 1 else {"schema": RECIPE_SET, "contracts": recipes}
    reference = references[0] if len(references) == 1 else {"contracts": references}
    elements = frozenset(signatures[cases[key][0]].result for key in consumers)
    return package_cases(design, root, exports, elements=elements, tile_recipe=recipe, cpu_reference=reference,
                         reference_source=reference_source(references[0]["kind"]))


def emit_tiles(design, cases, destination, *, seed, consumers=None):
    """Cache the checked input to target lowering. Simulator results never enter this cache."""
    from merlin.testgen.workload.corpus import software_identity

    if destination.exists():
        raise FileExistsError(destination)
    cases = dict(sorted(cases.items()))
    consumers = consumers or {}
    if consumers.keys() - cases.keys():
        raise ValueError("a tile consumer needs a selected product")
    signatures = virtual_tile_signatures(design)
    if not cases or any(not seeded_probes(design, mapping, signatures.get(mapping))
                        for mapping in {name for name, _ in cases.values()}):
        raise ValueError("a tile timing panel requires compatible seeded FP8 mappings")
    counts = {}
    for key, (mapping, shape) in cases.items():
        m, n, k = signatures[mapping].mnk
        grid = tile_grid(shape, (m, k, n))
        if (key != f"{mapping}:{'x'.join(map(str, shape))}" or min(shape) < 1
                or not fits_probe(grid, (m, k, n))):
            raise ValueError(f"invalid or oversized tile case {key!r}")
        if key in consumers and (shape != (m, k, n) or not consumers[key]
                                 or consumers[key] != rectifier(design, mapping, signatures[mapping])):
            raise ValueError(f"{key}: no compatible full-tile handoff")
        extra = 1 + int(returns_seed(design, mapping, consumers[key])) if key in consumers else 0
        counts["perf_" + key.replace(":", "_")] = prod(grid) + extra
    identity = {"design_sha256": design.sha256, "cases": cases, "consumers": consumers, "seed": seed,
                **software_identity()}

    def build(root):
        panel = root / "panel"
        receipt = _build(design, cases, panel, seed, consumers)
        write_pretty_json(root / "package.json", receipt | {"content_sha256": cache.tree_digest(panel)})

    entry = cache.memo("tests", "matrix-tiles", identity, build)
    receipt = json.loads((entry / "package.json").read_text())
    root = entry / "panel"
    if (cache.tree_digest(root) != receipt["content_sha256"]
            or [p.name for p in load_bundle(root / "bundle").programs] != list(counts)):
        raise ValueError("changed matrix tile bundle")
    for name, program in zip(counts, receipt["programs"], strict=True):
        interface = program["interface"]
        if (name != program["name"] or not program["final_check"] or interface["host_ops"]
                or interface["dispatches"] != {design.name: counts[name]}
                or sha256_file(root / "lowered" / name / "interface.mlir") != interface["sha256"]):
            raise ValueError(f"{name}: expected a fully placed, checked tile grid")
    for key, consumer in consumers.items():
        from merlin.compiler.frontend import ir
        from merlin.compiler.placement.outlined import dispatches

        name = "perf_" + key.replace(":", "_")
        module = ir.parse((root / "lowered" / name / "interface.mlir").read_text())
        product, lane, *rest = dispatches(module)
        if (not product.is_tile or not lane.is_elementwise or product.mapping != cases[key][0]
                or lane.mapping != consumer or tuple(lane.call.operands) != tuple(product.call.results)):
            raise ValueError(f"{name}: the selected consumer must read the matrix result directly")
        if rest:
            final, = rest
            if (not final.is_tile or final.mapping != product.mapping or len(final.call.operands) != 3
                    or final.call.operands[0] is product.call.operands[0]
                    or final.call.operands[1] is not product.call.operands[1]
                    or final.call.operands[2] is not lane.call.results[0]):
                raise ValueError(f"{name}: expected a shared weight and the vector result as seed")
    cache.materialize(root, destination)
    return receipt | {"cache_key": entry.name, "probe_seed": seed}
