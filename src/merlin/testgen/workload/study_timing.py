"""Generate application-shaped timing probes with exact CPU PyTorch goldens."""

from collections import Counter
from functools import partial
from math import isqrt, prod, sqrt

from merlin.common.digest import canonical_sha256, write_pretty_json
from merlin.contracts.numerics.arithmetic import bounded_signed_dot, signed_bounds
from merlin.testgen.workload.study_geometry import readout_name, readout_probes
from merlin.testgen.workload.study_operators import convolution_options

SCHEMA = "merlin.study_timing.v1"


def packed_convolution(options, kernel, image, weights, bias=None):
    """Sum a convolution whose operands are already in matrix layout: NHWC image, [taps * channels, filters] weights."""
    from torch.nn import functional as F

    weights = weights.reshape(kernel).permute(3, 2, 0, 1)
    sums = F.conv2d(image.permute(0, 3, 1, 2).int(), weights.int(), bias, **options)
    return sums.permute(0, 2, 3, 1).reshape(-1, kernel[-1])


def deployed(sums, scale=None):
    """End ``sums`` as networks deploy a layer: scaled after a ReLU, or clamped to signed bytes."""
    import torch

    class Layer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.sums = sums

        def forward(self, *inputs):
            acc = self.sums(*inputs)
            if scale is not None:
                acc = (acc.clamp_min(0).float() * scale).round()
            return acc.clamp(-128, 127).to(torch.int8)

    return Layer().eval()


def emit_biased_windows(design, report, destination, *, seed):
    """Capture compact direct-window cases with an explicit per-channel bias and signed readout."""
    import numpy as np
    import torch

    from merlin.common.digest import sha256_file
    from merlin.testgen.workload.pytorch_corpus import package_cases

    if report["design_sha256"] != design.sha256:
        raise ValueError("window probes require the study panel's exact design")
    cases = []
    for mapping in dict.fromkeys(name for name, _ in _dense(design, report)):
        bindings = design.software["readout_bindings"][mapping]
        if not any(binding.get("bias_preload") for binding in bindings.values()):
            continue
        m, n, k = design.software["mappings"][mapping]["tile"]
        for options in _convolutions(design, report, mapping):
            shapes = _witness_window(options, (m, k, n))
            flags = {key: shapes[key] for key in ("stride", "padding", "dilation", "groups")}
            batch, channels, height, width = shapes["input"]
            filters, _, kh, kw = shapes["weight"]
            kernel = (kh, kw, channels, filters)
            name = f"biased_window_{mapping}_{canonical_sha256(shapes)[:12]}"
            rng = np.random.default_rng(int(canonical_sha256([seed, name])[:16], 16))
            # Small mixed-sign inputs keep both exact interior values and saturation observable.
            arguments = tuple(torch.from_numpy(rng.integers(lo, hi, size=shape, dtype=dtype)) for lo, hi, shape, dtype in (
                (-4, 5, (max(2, batch), height, width, channels), np.int8),
                (-4, 5, (kh * kw * channels, filters), np.int8),
                (-150, 151, (filters,), np.int32),
            ))
            model = deployed(partial(packed_convolution, flags, kernel))
            with torch.no_grad():
                expected = model(*arguments).numpy()
                unbiased = model(*arguments[:2], torch.zeros_like(arguments[2])).numpy()
            if np.array_equal(expected, unbiased):
                raise ValueError(f"{name}: output does not depend on bias")
            source = destination / "sources" / name
            source.mkdir(parents=True, exist_ok=False)
            torch.export.save(torch.export.export(model, arguments), source / "program.pt2")
            cases.append((name, source, arguments, [expected]))
    receipt = package_cases(design, destination, cases)
    if not all(program["final_check"] for program in receipt["programs"]):
        raise ValueError("a biased window failed its interface golden")
    bundle = {"path": "bundle/bundle.json", "sha256": receipt["bundle_sha256"]}
    names = [name for name, *_ in cases]
    record = {"schema": "merlin.functional_gate.v1", "target": design.name, "design_sha256": design.sha256,
              "sources": [{"sha256": canonical_sha256(report)}], "uncovered": [], "selected": names, "seed": seed,
              "replay": {"ok": True, "verification_sha256": sha256_file(destination / "verification.json")},
              "full_cases": {name: {"program": name, "family": "convolution", "comparison": "exact",
                                    "placement": "mixed", "artifacts": {"bundle": bundle}} for name in names}}
    write_pretty_json(destination / "gate.json", record)
    return record


def _dense(design, report):
    """Keep a tile, an independent tail, and a frequently used application shape."""
    roster = report["performance_cover"]["selected_cases"]
    candidates = report["performance_candidates"]
    for contract in report["functional_mapping_contracts"]:
        if "tile_mkn" not in contract:
            continue
        mapping, tile = contract["mapping"], tuple(contract["tile_mkn"])
        probes = readout_probes(design, mapping)
        if not probes:
            continue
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


def module_windows(options, tile):
    """Small, real multi-tap channel tails. Retain the full filter stripe and input depth."""
    m, k, n = tile
    _, c, height, width = options["input"]
    filters, _, kh, kw = options["weight"]
    if not (c < k and kw > 1 and options["groups"] == 1 and _padded(options)):
        return
    minimum = max(d * (s - 1) + 1 for d, s in zip(options["dilation"], (kh, kw), strict=True))
    for side in (2 * m, 3 * m):
        if minimum <= side < min(height, width):
            yield options | {"input": [1, c, side, side], "weight": [min(filters, 4 * n), c, kh, kw]}


def module_convolution(options, weight, bias):
    """Bind module parameters as signed bytes. Widen only for PyTorch's CPU accumulation."""
    import torch

    class Layer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            filters, channels, kh, kw = weight.shape
            self.conv = torch.nn.Conv2d(channels, filters, (kh, kw), bias=bias is not None, **options)
            self.conv.weight = torch.nn.Parameter(weight, requires_grad=False)
            if bias is not None:
                self.conv.bias = torch.nn.Parameter(bias, requires_grad=False)

        def forward(self, image):
            params = {"weight": self.conv.weight.int()}
            if self.conv.bias is not None:
                params["bias"] = self.conv.bias
            return torch.func.functional_call(self.conv, params, (image.int(),), strict=True)

    return Layer().eval()


def _shared_witness_shapes(tile, capacity):
    """Probe multi-tile K and accumulator reuse with shapes distinct from grading anchors."""
    m, k, n = tile
    yield "reduction_tail", (m, 2 * k + 1, n), 2, 1
    if capacity > 2 and m > 1:
        yield "capacity_tail", (m - 1, k, n), capacity + 2, 2


def _raw_shared_shapes(contract, *, development):
    """Cross a second row tile and a second column tile on separate raw products."""
    if "raw" not in contract["readouts"]:
        return ()
    m, k, n = contract["tile_mkn"]
    if development:
        # A partial last row and a partial second column exercise both tails.
        return ((m + 1, k + 1, n), (1, k, n + 1))
    return ((2 * m, 2 * k, n), (2 * m - 1, 2 * k + 1, max(1, n - 1)),
            (m, max(1, k - 1), 2 * n))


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


def _tile_performance(design, report, destination, development):
    from merlin.oot.grading.probe import eval_seed
    from merlin.testgen.workload.study_panel import _emit_selected, _selected
    from merlin.testgen.workload.study_precision import dense_holdout

    rows = _selected(report)
    if development:
        rows = {key: row for key, row in rows.items() if row["family"] != "application-window"}
    else:
        # Reserve whole physical grids, even when a public shape has a padded tail.
        rows.update(_selected(dense_holdout(design, report)))
    seed = None if development else ["qualification", eval_seed(None)]
    receipt = _emit_selected(design, report, destination, seed, rows)
    families, sources = {}, {}
    for key, row in rows.items():
        name = "perf_" + key.replace(":", "_")
        if not development and (sites := row.get("application_sites")):
            sources[name] = {"source_sha256": canonical_sha256(sites), "occurrences": row["application_occurrences"],
                             "sites": sites}
        families.setdefault(row.get("family", "unseen-grid"), []).append(name)
    return _write_panel(design, report, destination, development, receipt, families, sources, {}, {})


def _timing_inputs(seed_name, shapes, bounds, *, bias=0, repeated_rows=()):
    """Paired probes draw the same operands before any constraints are applied."""
    import numpy as np
    import torch

    rng = np.random.default_rng(int(canonical_sha256([seed_name, shapes])[:16], 16))
    inputs = tuple(torch.from_numpy(rng.integers(*bounds, endpoint=True, size=shape, dtype=np.int8))
                   for shape in shapes)
    for index in repeated_rows:
        inputs[index][1:] = inputs[index][:1].clone()
    if bias:
        inputs += (torch.from_numpy(rng.integers(-512, 512, size=(bias,), dtype=np.int32)),)
    return inputs


def emit_performance(design, report, destination, *, development=False):
    import torch

    from merlin.testgen.workload.pytorch_corpus import package_cases

    class Projection(torch.nn.Module):
        def __init__(self, bounds, scale):
            super().__init__()
            self.bounds, self.scale = bounds, scale

        def forward(self, weight, *activations):
            outputs = tuple((_int_mm(x, weight).float() * self.scale).round().clamp(*self.bounds).to(torch.int8)
                            for x in activations)
            return outputs[0] if len(outputs) == 1 else outputs

    class RawPair(torch.nn.Module):
        def forward(self, weight, left, right):
            return _int_mm(left, weight), _int_mm(right, weight)

    def _conv2d(options, x, weight, bias=None):
        return torch.nn.functional.conv2d(x.int(), weight.int(), bias, **options)

    _int_mm = torch.ops.aten._int_mm.default
    if report["design_sha256"] != design.sha256:
        raise ValueError("timing probes require the study panel's exact design")
    if any("grid_mkn" in row for row in report["performance_candidates"].values()):
        return _tile_performance(design, report, destination, development)
    destination.mkdir(parents=True, exist_ok=False)
    dense = list(_dense(design, report))
    if not dense:
        raise ValueError("the design has no supported signed INT8 scaled projection")
    families = {}
    minimum_groups = {}
    cases = []

    def capture(family, name, model, shapes, operand_bounds, *, bias=0, module=None,
                repeated_rows=(), paired_with=None):
        inputs = _timing_inputs(paired_with or name, shapes, operand_bounds, bias=bias, repeated_rows=repeated_rows)
        with torch.no_grad():
            outputs = [value.numpy() for value in torch.utils._pytree.tree_leaves(model(*inputs))]
        if module is not None:
            model, inputs = module(*inputs[1:]), inputs[:1]
        source = destination / "sources" / name
        source.mkdir(parents=True)
        torch.export.save(torch.export.export(model, inputs), source / "program.pt2")
        families.setdefault(family, []).append(name)
        cases.append((name, source, inputs, outputs))

    def capture_convolution(mapping, options, operand_bounds, suffix="", *, module=False):
        flags = {key: options[key] for key in ("stride", "padding", "dilation", "groups")}
        name = f"conv_{mapping}_{canonical_sha256(options)[:12]}{suffix}"
        # Alternate the two exits. Operands and scale keep typical sums inside the output range.
        spread, scale = sqrt(prod(options["weight"][1:])), None
        if len(families.get("convolution", ())) % 2:
            low = max(1, round(sqrt(3 * 64 / spread)))
            operand_bounds = (-low, low)
        else:
            scale = 3 * 64 / (operand_bounds[1] ** 2 * spread)
        filters, channels, kh, kw = options["weight"]
        batch, _, height, width = options["input"]
        bias, layer = filters if options["bias"] is not None else 0, None
        sums = partial(packed_convolution, flags, (kh, kw, channels, filters))
        shapes = [(batch, height, width, channels), (kh * kw * channels, filters)]
        if module:   # a framework layer owns its weights, in the framework's layout
            sums, shapes = partial(_conv2d, flags), [options["input"], options["weight"]]
            layer = lambda weight, bias=None: deployed(module_convolution(flags, weight, bias), scale)  # noqa: E731
        capture("convolution", name, deployed(sums, scale), shapes, operand_bounds, bias=bias, module=layer)

    bounds = {}
    contracts = {row["mapping"]: row for row in report["functional_mapping_contracts"] if "tile_mkn" in row}
    tiles = {name: tuple(row["tile_mkn"]) for name, row in contracts.items()}
    seen_shapes = Counter()
    for mapping, (m, k, n) in dense:
        if development and seen_shapes[mapping] >= 2:
            continue
        seen_shapes[mapping] += 1
        reduction = design.numerics["reductions"][design.software["mappings"][mapping]["reduction"]]
        formats = design.numerics["formats"]
        operand = formats[reduction["operand"]]
        # readout_probes admits only a bound scaled exit returning to the operand grid.
        bounds[mapping] = signed_bounds(operand["bits"])
        shape = f"{m}x{k}x{n}"
        model = Projection(bounds[mapping], 0.5)
        capture("int8-readout", readout_name(mapping, (m, k, n)), model, [(k, n), (m, k)], bounds[mapping])
        spec = design.software["mappings"][mapping]
        if "rhs" not in spec.get("retained_inputs", ()):
            continue
        capture("shared-projection", f"shared_{mapping}_{shape}", model, [(k, n), (m, k), (m, k)], bounds[mapping])
        storage = spec["result_storage"]
        capacity = design.memory(storage)["bytes"] // design.tile_storage(mapping)["bytes"][storage]
        tile_m, tile_n, tile_k = spec["tile"]
        if (m, n, k) == (tile_m, tile_n, tile_k):
            for height, depth, width in _raw_shared_shapes(contracts[mapping], development=development):
                if bounded_signed_dot(design, mapping, depth):
                    case = f"shared_{mapping}_{height}x{depth}x{width}_raw"
                    capture("shared-projection", case, RawPair(),
                            [(depth, width), (height, depth), (height, depth)], bounds[mapping])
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
    from merlin.testgen.workload.study_connected import capture_blocks

    sources = {}
    usage = Counter()
    for mapping, operand_bounds in bounds.items():
        if not development:
            # The cheapest captured tail can differ from the compact joint tail.
            for name, (m, k, n) in readout_probes(design, mapping).items():
                if name not in families["int8-readout"]:
                    capture("int8-readout", name, Projection(operand_bounds, 0.5), [(k, n), (m, k)], operand_bounds)
        sources.update(capture_blocks(design, report, mapping, tiles[mapping], operand_bounds, capture, development))
        for app in report["captures"]:
            for phase in app["phases"]:
                for signature in phase["aten_signatures"].values():
                    options = convolution_options(signature)
                    if options and options["groups"] == 1 and bounded_signed_dot(design, mapping, prod(options["weight"][1:])):
                        usage["convolution"] += phase["invocations"] * len(signature["sites"])
        for row in report["performance_candidates"].values():
            if row["mapping"] == mapping:
                usage["int8-readout"] += row.get("application_occurrences", 0)
        extra = None
        storage = design.software["mappings"][mapping]["operand_storage"]
        for original in _convolutions(design, report, mapping):
            options = original
            if development:
                for window in module_windows(original, tiles[mapping]):
                    capture_convolution(mapping, window, operand_bounds, suffix="_module", module=True)
                options = _witness_window(original, tiles[mapping])
                # Keep one compact overflow witness across the captured spatial regimes.
                if extra is None:
                    extra = _witness_weight_boundary(original, tiles[mapping], design.memory(storage)["rows"])
            capture_convolution(mapping, options, operand_bounds)
        if extra is not None:
            capture_convolution(mapping, extra, operand_bounds, suffix="_weight_capacity")
    receipt = package_cases(design, destination, cases)
    return _write_panel(design, report, destination, development, receipt, families, sources, minimum_groups, usage)


def _write_panel(design, report, destination, development, receipt, families, sources, minimum_groups, usage):
    if not all(program["final_check"] for program in receipt["programs"]):
        raise ValueError("a performance probe failed its interface golden")
    panel = {"schema": SCHEMA, "target": design.name, "design_sha256": design.sha256,
             "study_panel_sha256": canonical_sha256(report), "bundle_sha256": receipt["bundle_sha256"],
             "families": {name: cases for name, cases in families.items() if cases},
             "minimum_groups": minimum_groups}
    for family, names in families.items():
        matched = {sources[name]["source_sha256"]: sources[name]["occurrences"] for name in names if name in sources}
        if matched:
            usage[family] = sum(matched.values())
    panel["application_occurrences"] = {k: v for k, v in usage.items() if k in families}
    panel["sources"] = sources
    if development:
        panel["development"] = True
    write_pretty_json(destination / "panel.json", panel)
    return panel
