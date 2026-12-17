"""Generate application-shaped timing probes with exact CPU PyTorch goldens."""

from collections import Counter
from math import isqrt, prod

from merlin.common.digest import canonical_sha256, write_pretty_json
from merlin.contracts.numerics.arithmetic import bounded_signed_dot, signed_bounds
from merlin.testgen.workload.study_operators import convolution_options

SCHEMA = "merlin.study_timing.v1"
FAMILIES = ("int8-readout", "shared-projection", "convolution")
SCALED_STEPS = ["convert_f32_rne", "multiply_f32_rne", "round_even", "saturate"]


def _dense(design, report):
    """Keep a tile, an independent tail, and a frequently used application shape."""
    roster = report["performance_cover"]["selected_cases"]
    candidates = report["performance_candidates"]
    for contract in report["functional_mapping_contracts"]:
        if "tile_mkn" not in contract or "scaled" not in contract["readouts"]:
            continue
        if design.numerics["readouts"]["scaled"]["steps"] != SCALED_STEPS:
            continue
        mapping, tile = contract["mapping"], tuple(contract["tile_mkn"])
        shapes = [tuple(candidates[key]["shape_mkn"]) for key in roster if candidates[key]["mapping"] == mapping]
        ranked = sorted(shapes, key=lambda shape: (prod(shape), shape))
        tail = next((shape for shape in ranked if min(shape) > 1 and
                     any(size % step for size, step in zip(shape, tile, strict=True))), tile)
        usage = Counter({tuple(row["shape_mkn"]): row.get("application_occurrences", 0)
                         for row in candidates.values() if row["mapping"] == mapping and row.get("application_sites")})
        anchor = max(usage.keys() & set(shapes), key=lambda shape: (usage[shape], prod(shape), shape), default=tile)
        for shape in dict.fromkeys((tile, tail, anchor)):
            yield mapping, shape


def _convolutions(design, report, mapping):
    """Keep captured convolution regimes and a matched unpadded spatial control."""
    geometries = Counter()
    options_by_key = {}
    for capture in report["captures"]:
        for phase in capture["phases"]:
            for signature in phase["aten_signatures"].values():
                options = convolution_options(signature)
                if options is None or options["groups"] != 1:
                    continue
                if not bounded_signed_dot(design, mapping, prod(options["weight"][1:])):
                    continue
                key = canonical_sha256(options)
                options_by_key[key] = options
                geometries[key] += max(1, len(signature["sites"]))
    ordered = [options_by_key[key] for key in sorted(geometries, key=lambda key: (-geometries[key], key))]
    seen = set()
    for options in ordered:
        padded = _padded(options)
        spatial = prod(options["weight"][-2:]) > 1
        regime = (spatial, any(step > 1 for step in options["stride"]), padded)
        if regime not in seen:
            seen.add(regime)
            yield options
    for options in ordered:
        stride = any(step > 1 for step in options["stride"])
        regime = (True, stride, False)
        if (regime not in seen and prod(options["weight"][-2:]) > 1 and _padded(options)
                and all(size >= dilation * (kernel - 1) + 1 for size, dilation, kernel in
                        zip(options["input"][-2:], options["dilation"], options["weight"][-2:], strict=True))):
            seen.add(regime)
            yield options | {"padding": [0, 0]}


def _padded(options):
    padding = options["padding"]
    return padding == "same" if isinstance(padding, str) else any(padding)


def _witness_window(options, tile):
    m, k, n = tile
    kh, kw = options["weight"][-2:]
    sh, sw = options["stride"]
    dh, dw = options["dilation"]
    _, channels, height, width = options["input"]
    channels = min(channels, max(1, k // (kh * kw)) + 1)
    filters = min(options["weight"][0], n + 1)
    # Keep several neighboring windows and a tile tail, bounded by the original shape.
    side = max(2, isqrt(m))
    height = min(height, dh * (kh - 1) + sh * (side - 1) + 1)
    width = min(width, dw * (kw - 1) + sw * (side - 1) + 1)
    return options | {"input": [1, channels, height, width], "weight": [filters, channels, kh, kw]}


def _shared_witness_shapes(tile, capacity):
    """Probe multi-tile K and accumulator reuse with shapes distinct from grading anchors."""
    m, k, n = tile
    yield "reduction_tail", (m, 2 * k + 1, n), 2, 1
    if capacity > 2 and m > 1:
        yield "capacity_tail", (m - 1, k, n), capacity + 2, 2


def _witness_weight_boundary(options, tile, operand_rows):
    """Keep the application reduction and cross the full-RHS residency limit."""
    row_tile, channel_tile, filter_tile = tile
    channels = options["weight"][1]
    taps = prod(options["weight"][-2:])
    # Each output tile consumes one channel tile for every channel block and tap.
    panel = taps * ((channels + channel_tile - 1) // channel_tile) * channel_tile
    resident_tiles = (operand_rows - row_tile) // panel
    filters = resident_tiles * filter_tile + 1
    if taps <= 1 or resident_tiles < 1 or filters > options["weight"][0]:
        return None
    spatial = _witness_window(options, tile)["input"]
    return options | {"input": [1, channels, *spatial[-2:]],
                      "weight": [filters, channels, *options["weight"][-2:]]}


def emit_performance(design, report, destination, *, development=False):
    import numpy as np
    import torch
    from torch.nn import functional as F

    from merlin.testgen.workload.pytorch_corpus import package_cases

    class Projection(torch.nn.Module):
        def __init__(self, bounds, scale):
            super().__init__()
            self.bounds, self.scale = bounds, scale

        def forward(self, weight, *activations):
            outputs = tuple((_int_mm(x, weight).float() * self.scale).round().clamp(*self.bounds).to(torch.int8)
                            for x in activations)
            return outputs[0] if len(outputs) == 1 else outputs

    class Convolution(torch.nn.Module):
        def __init__(self, options):
            super().__init__()
            self.options = options

        def forward(self, x, weight, bias=None):
            return F.conv2d(x.int(), weight.int(), bias, **self.options)

    _int_mm = torch.ops.aten._int_mm.default
    if report["design_sha256"] != design.sha256:
        raise ValueError("timing probes require the study panel's exact design")
    destination.mkdir(parents=True, exist_ok=False)
    dense = list(_dense(design, report))
    if not dense:
        raise ValueError("the design has no supported signed INT8 scaled projection")
    families = {family: [] for family in FAMILIES}
    minimum_groups = {}
    cases = []

    def capture(family, name, model, shapes, operand_bounds, *, bias=False):
        rng = np.random.default_rng(int(canonical_sha256([name, shapes])[:16], 16))
        inputs = tuple(torch.from_numpy(rng.integers(*operand_bounds, endpoint=True, size=shape, dtype=np.int8))
                       for shape in shapes)
        if bias:
            inputs += (torch.from_numpy(rng.integers(-512, 512, size=(shapes[1][0],), dtype=np.int32)),)
        with torch.no_grad():
            outputs = [value.numpy() for value in torch.utils._pytree.tree_leaves(model(*inputs))]
        source = destination / "sources" / name
        source.mkdir(parents=True)
        torch.export.save(torch.export.export(model, inputs), source / "program.pt2")
        families[family].append(name)
        cases.append((name, source, inputs, outputs))

    def capture_convolution(mapping, options, operand_bounds, suffix=""):
        flags = {key: options[key] for key in ("stride", "padding", "dilation", "groups")}
        name = f"conv_{mapping}_{canonical_sha256(options)[:12]}{suffix}"
        capture("convolution", name, Convolution(flags), [options["input"], options["weight"]], operand_bounds,
                bias=options["bias"] is not None)

    bounds = {}
    tiles = {row["mapping"]: tuple(row["tile_mkn"]) for row in report["functional_mapping_contracts"]
             if "tile_mkn" in row}
    seen_shapes = Counter()
    for mapping, (m, k, n) in dense:
        if development and seen_shapes[mapping] >= 2:
            continue
        seen_shapes[mapping] += 1
        reduction = design.numerics["reductions"][design.software["mappings"][mapping]["reduction"]]
        formats = design.numerics["formats"]
        operand = formats[reduction["operand"]]
        output = formats[design.numerics["readouts"]["scaled"]["output"]]
        if any(fmt["kind"] != "signed_integer" or fmt["bits"] != 8 for fmt in (operand, output)):
            raise ValueError("the PyTorch timing generator requires signed INT8 inputs and outputs")
        bounds[mapping] = signed_bounds(operand["bits"])
        shape = f"{m}x{k}x{n}"
        model = Projection(signed_bounds(output["bits"]), 0.5)
        capture("int8-readout", f"int8_{mapping}_{shape}", model, [(k, n), (m, k)], bounds[mapping])
        spec = design.software["mappings"][mapping]
        if "rhs" not in spec.get("retained_inputs", ()):
            continue
        capture("shared-projection", f"shared_{mapping}_{shape}", model, [(k, n), (m, k), (m, k)], bounds[mapping])
        storage = spec["result_storage"]
        capacity = design.memory(storage)["bytes"] // design.tile_storage(mapping)["bytes"][storage]
        tile_m, tile_n, tile_k = spec["tile"]
        if (m, n, k) == (tile_m, tile_n, tile_k):
            if development:
                shapes = _shared_witness_shapes((tile_m, tile_k, tile_n), capacity)
            else:
                # Cross capacity with a tail that can still share one weight load.
                shapes = [("capacity_tail", (m, k, n), capacity + 2, 2)] if capacity > 2 else []
            for label, (rows, reduction, columns), count, groups in shapes:
                if not bounded_signed_dot(design, mapping, reduction):
                    continue
                case = f"shared_{mapping}_{rows}x{reduction}x{columns}_{label}"
                capture("shared-projection", case, model,
                        [(reduction, columns), *([(rows, reduction)] * count)], bounds[mapping])
                minimum_groups[case] = groups
    for mapping, operand_bounds in bounds.items():
        extra = None
        storage = design.software["mappings"][mapping]["operand_storage"]
        for original in _convolutions(design, report, mapping):
            options = original
            if development:
                options = _witness_window(original, tiles[mapping])
                # Keep one compact overflow witness across the captured spatial regimes.
                if extra is None:
                    extra = _witness_weight_boundary(original, tiles[mapping], design.memory(storage)["rows"])
            capture_convolution(mapping, options, operand_bounds)
        if extra is not None:
            capture_convolution(mapping, extra, operand_bounds, suffix="_weight_capacity")
    receipt = package_cases(design, destination, cases)
    if not all(program["final_check"] for program in receipt["programs"]):
        raise ValueError("a performance probe failed its interface golden")
    panel = {"schema": SCHEMA, "target": design.name, "design_sha256": design.sha256,
             "study_panel_sha256": canonical_sha256(report), "bundle_sha256": receipt["bundle_sha256"],
             "families": {name: cases for name, cases in families.items() if cases},
             "minimum_groups": minimum_groups}
    if development:
        panel["development"] = True
    write_pretty_json(destination / "panel.json", panel)
    return panel
