"""Generate application-shaped timing probes with exact CPU PyTorch goldens."""

from collections import Counter
from functools import partial
from math import isqrt, prod, sqrt

from merlin.common.digest import canonical_sha256, write_pretty_json
from merlin.contracts.numerics.arithmetic import bounded_signed_dot, signed_bounds, signed_dot_derivation
from merlin.testgen.workload.study_geometry import convolution_output, readout_name, readout_probes
from merlin.testgen.workload.study_operators import convolution_options

SCHEMA = "merlin.study_timing.v1"


def _check_accumulator(options):
    """Keep the exported contraction and CPU golden on the same signed i32 arithmetic."""
    dilation = options.get("dilation", 1)
    axes = (dilation,) if isinstance(dilation, int) else dilation
    if any(axis != 1 for axis in axes):
        raise ValueError("non-unit dilation requires an int32 PyTorch CPU convolution kernel")


def _conv2d(options, image, weights, bias=None):
    from torch.nn import functional as F

    _check_accumulator(options)
    return F.conv2d(image.int(), weights.int(), bias, **options)


def packed_convolution(options, kernel, image, weights, bias=None):
    """Sum a convolution whose operands are already in matrix layout: NHWC image, [taps * channels, filters] weights."""
    weights = weights.reshape(kernel).permute(3, 2, 0, 1)
    sums = _conv2d(options, image.permute(0, 3, 1, 2), weights, bias)
    return sums.permute(0, 2, 3, 1).reshape(-1, kernel[-1])


def deployed(sums, scale=None):
    """End ``sums`` as networks deploy a layer: scaled after a ReLU, or clamped to signed bytes."""
    import torch

    class Layer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.sums = sums
            self.activation = torch.nn.ReLU()

        def forward(self, *inputs):
            acc = self.sums(*inputs)
            if scale is not None:
                coefficients = scale
                if isinstance(scale, tuple):
                    # Keep the coefficients in the computation as literal column runs.
                    coefficients = torch.cat([torch.full((width,), value, dtype=torch.float32)
                                              for width, value in scale])
                acc = (self.activation(acc).float() * coefficients).round()
            return acc.clamp(-128, 127).to(torch.int8)

    return Layer().eval()


def _biased_capture(destination, name, seed, image, kernel, flags):
    import numpy as np
    import torch

    batch, height, width, channels = image
    kh, kw, _, filters = kernel
    rng = np.random.default_rng(int(canonical_sha256([seed, name])[:16], 16))
    # Small mixed-sign inputs keep both exact interior values and saturation observable.
    arguments = tuple(torch.from_numpy(rng.integers(lo, hi, size=shape, dtype=dtype)) for lo, hi, shape, dtype in (
        (-4, 5, (batch, height, width, channels), np.int8),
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
    return name, source, arguments, [expected]


def _module_twin(capture, kernel, flags):
    """Reuse all three operands and the packed CPU result in PyTorch's native layouts."""
    import torch

    name, source, (image, weights, bias), (golden,) = capture
    _check_accumulator(flags)
    batch, height, width, _ = image.shape
    oh, ow = convolution_output((height, width), kernel[:2], flags["stride"], flags["padding"], flags["dilation"])
    expected = golden.reshape(batch, oh, ow, kernel[-1]).transpose(0, 3, 1, 2).copy()
    arguments = (image.permute(0, 3, 1, 2).contiguous(),)
    weight = weights.reshape(kernel).permute(3, 2, 0, 1).contiguous()
    model = deployed(module_convolution(flags, weight, bias))
    name += "_module"
    folder = source.with_name(name)
    folder.mkdir()
    torch.export.save(torch.export.export(model, arguments), folder / "program.pt2")
    _write_module(folder, model.sums.conv, scale=None)
    return name, folder, arguments, [expected]


def validate_window_cases(design, cases):
    """Require a bounded signed convolution with bias and an identity-scale signed byte exit."""
    if not cases:
        raise ValueError("no convolution probes were selected")
    for key, (mapping, shape) in cases.items():
        if len(shape) != 6 or any(type(n) is not int or n <= 0 for n in shape) or shape[-1] % 2 == 0:
            raise ValueError(f"{key}: expected positive NHWC, output channels and an odd square kernel")
        _, _, _, channels, _, kernel = shape
        spec = design.software["mappings"].get(mapping, {})
        bindings = design.software["readout_bindings"].get(mapping, {})
        if (spec.get("operation") != "matmul" or not bindings.get("raw", {}).get("bias_preload")
                or not bindings.get("scaled", {}).get("scale")):
            raise ValueError(f"{key}: expected a matmul with bias preload and scaled readout")
        bound = signed_dot_derivation(design, mapping, channels * kernel**2)
        if not bound or bound["sum_abs_bound"] + 150 >= 1 << (bound["accumulator_signed_bits"] - 1):
            raise ValueError(f"{key}: cannot prove the signed convolution and bias fit the accumulator")


def emit_window_cases(design, cases, destination, *, seed):
    """Capture declared SAME windows without growing or rounding the requested extents."""
    from merlin.testgen.workload.pytorch_corpus import package_cases

    validate_window_cases(design, cases)
    destination.mkdir(parents=True, exist_ok=False)
    captures = []
    for mapping, shape in cases.values():
        batch, height, width, channels, filters, size = shape
        name = f"window_{mapping}_" + "x".join(map(str, shape))
        flags = {"stride": 1, "padding": size // 2, "dilation": 1, "groups": 1}
        captures.append(_biased_capture(destination, name, seed, (batch, height, width, channels),
                                        (size, size, channels, filters), flags))
    receipt = package_cases(design, destination, captures)
    receipt["probe_seed"] = seed
    return receipt


def emit_biased_windows(design, report, destination, *, seed):
    """Capture compact direct-window cases with an explicit per-channel bias and signed readout."""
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
        windows = _convolutions(design, report, mapping)
        for shapes in _biased_witnesses(windows, (m, k, n)):
            flags = {key: shapes[key] for key in ("stride", "padding", "dilation", "groups")}
            batch, channels, height, width = shapes["input"]
            filters, _, kh, kw = shapes["weight"]
            kernel = (kh, kw, channels, filters)
            name = f"biased_window_{mapping}_{canonical_sha256(shapes)[:12]}"
            packed = _biased_capture(destination, name, seed, (max(2, batch), height, width, channels),
                                     kernel, flags)
            cases.extend((packed, _module_twin(packed, kernel, flags)))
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


def _biased_witnesses(windows, tile):
    """Exercise independent spatial offsets once when symmetric padding hides swaps."""
    rectangular = None
    covered = False
    for options in windows:
        shapes = _witness_window(options, tile)
        yield shapes
        padding = shapes["padding"]
        if isinstance(padding, str):
            continue
        ph, pw = padding
        covered |= ph != pw
        kh = shapes["weight"][2]
        if ph == pw and pw and shapes["input"][2] >= (kh - 1) * shapes["dilation"][0] + 1:
            rectangular = shapes | {"padding": [0, pw]}
    if rectangular is not None and not covered:
        yield rectangular


def _readout_witnesses(tile, scored):
    """Keep the native K and N for one aligned probe and cross one M tail for the other."""
    m, k, n = tile
    # There are at most len(scored) forbidden row counts per residue class.
    for tail in range(min(2, m)):
        for multiple in range(1, len(scored) + 2):
            shape = multiple * m - tail, k, n
            if shape not in scored:
                yield shape
                break


def _dense(design, report, *, development=False):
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
        shapes = dict.fromkeys((tile, tail, anchor))
        if development:
            shapes = _readout_witnesses(tile, set(shapes) | set(probes.values()))
        for shape in shapes:
            yield mapping, shape


def _captured_windows(design, report, mapping):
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
                geometries[key] += phase.get("invocations", 1) * max(1, len(signature["sites"]))
    return [options_by_key[key] for key in sorted(geometries, key=lambda key: (-geometries[key], key))]


def _convolutions(design, report, mapping):
    """Keep captured convolution regimes and a matched unpadded spatial control."""
    ordered = _captured_windows(design, report, mapping)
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


def _streaming_windows(ordered, capacity):
    """Cross image and filter residency limits with a second independent image.

    For byte operands, use physical input and filter bytes instead of the
    expanded patch matrix. Keep one captured window per storage regime.
    """
    seen = set()
    for options in ordered:
        batch, channels, h, w = options["input"]
        kh, kw = options["weight"][-2:]
        if kh * kw == 1 or any(step != 1 for step in options["stride"]):
            continue
        if not _padded(options) or h < kh or w < kw:
            continue
        image, weights = channels * h * w, prod(options["weight"])
        regime = ((batch + 1) * image > capacity, weights > capacity, 2 * weights > capacity,
                  image + weights > capacity)
        if regime in seen:
            continue
        seen.add(regime)
        yield options | {"input": [batch + 1, channels, h, w]}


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

    _check_accumulator(options)

    class Layer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            filters, channels, kh, kw = weight.shape
            self.conv = torch.nn.Conv2d(channels * options.get("groups", 1), filters, (kh, kw), bias=bias is not None, **options)
            self.conv.weight = torch.nn.Parameter(weight, requires_grad=False)
            if bias is not None:
                self.conv.bias = torch.nn.Parameter(bias, requires_grad=False)

        def forward(self, image):
            params = {"weight": self.conv.weight.int()}
            if self.conv.bias is not None:
                params["bias"] = self.conv.bias
            return torch.func.functional_call(self.conv, params, (image.int(),), strict=True)

    return Layer().eval()


def _write_module(folder, layer, *, scale, relu=False):
    """Publish a runnable layer with the flat (parameters, input) ABI of the bundle."""
    import torch

    bias = layer.bias is not None
    if isinstance(layer, torch.nn.Conv2d):
        constructor = (
            f"nn.Conv2d({layer.in_channels}, {layer.out_channels}, {layer.kernel_size},\n"
            f"                               stride={layer.stride}, padding={layer.padding!r},\n"
            f"                               dilation={layer.dilation}, groups={layer.groups}, bias={bias}, device='meta')"
        )
    elif isinstance(layer, torch.nn.Linear):
        constructor = f"nn.Linear({layer.in_features}, {layer.out_features}, bias={bias}, device='meta')"
    else:
        raise ValueError("expected a convolution or linear layer")
    params = '"weight": weight.int()'
    if bias:
        params += ', "bias": bias'
    lines = [
        '"""Run the recorded signed parameters and preserve the int32 accumulator result."""',
        "", "import torch", "from torch import nn", "", "",
        "class Case(nn.Module):",
        "    def __init__(self):",
        "        super().__init__()",
        f"        self.layer = {constructor}",
    ]
    if relu:
        lines.append("        self.activation = nn.ReLU()")
    lines.extend([
        "",
        "    def forward(self, weight, bias, x):" if bias else "    def forward(self, weight, x):",
        f"        params = {{{params}}}",
        "        y = torch.func.functional_call(self.layer, params, (x.int(),), strict=True)",
    ])
    if relu:
        lines.append("        y = self.activation(y)")
    if scale is not None:
        lines.append(f"        y = (y.float() * {float(scale)!r}).round()")
    lines.append("        return y.clamp(-128, 127).to(torch.int8)")
    (folder / "program.py").write_text("\n".join(lines) + "\n")


def _linear_twin(capture, scale):
    """Compare a parameter-owning Linear against the same signed dot and readout."""
    import torch

    name, source, (weight, activation), outputs = capture
    k, n = weight.shape

    class Projection(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layer = torch.nn.Linear(k, n, bias=False, device="meta")
            self.layer.weight = torch.nn.Parameter(weight.T.contiguous(), requires_grad=False)

        def forward(self, x):
            params = {"weight": self.layer.weight.int()}
            y = torch.func.functional_call(self.layer, params, (x.int(),), strict=True)
            return (y.float() * scale).round().clamp(-128, 127).to(torch.int8)

    model = Projection().eval()
    name += "_module"
    folder = source.with_name(name)
    folder.mkdir()
    torch.export.save(torch.export.export(model, (activation,)), folder / "program.pt2")
    _write_module(folder, model.layer, scale=scale)
    return name, folder, (activation,), outputs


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


def _readout_pair(design, mapping, windows, tile, *, development):
    """Match a uniform coefficient against a change on a legal store boundary.

    Use the first captured spatial regime that spans multiple scale groups. The
    compact witness ends one column into the second group. Scored shapes retain
    the source geometry. Both use fresh inputs with a synthesized channel bias.
    """
    bindings = design.software["readout_bindings"][mapping]
    columns = bindings.get("scaled", {}).get("scale_columns")
    if not (type(columns) is int and columns > 0 and bindings.get("raw", {}).get("bias_preload")):
        return None
    for window in windows:
        filters, channels, kh, kw = window["weight"]
        if filters <= columns or kh * kw <= 1:
            continue
        witness = _witness_window(window, tile)
        witness = witness | {"weight": [columns + 1, *witness["weight"][1:]]}
        if witness == window:
            continue
        options = witness if development else window
        count, depth, *_ = options["weight"]
        bound = signed_dot_derivation(design, mapping, kh * kw * depth)
        if not bound or bound["sum_abs_bound"] + 512 >= 1 << (bound["accumulator_signed_bits"] - 1):
            continue
        runs = tuple(min(columns, count - offset) for offset in range(0, count, columns))
        return options, runs
    return None


def _saturating_windows(design, mapping, windows, tile, *, development):
    """Exercise a bias seed and a signed exit on interior and padded spatial domains."""
    bindings = design.software["readout_bindings"][mapping]
    if not any(exit.get("bias_preload") for exit in bindings.values()):
        return
    # Prefer a pair differing only in padding. Otherwise retain application order.
    def geometry(window):
        return {k: v for k, v in window.items() if k != "padding"}

    matched = [w for w in windows if any(geometry(w) == geometry(other)
               and _padded(w) != _padded(other) for other in windows)]
    seen = set()
    for source in [*matched, *windows]:
        _, _, kh, kw = source["weight"]
        padded = _padded(source)
        if kh * kw == 1 or padded in seen:
            continue
        window = source
        if development:
            # Keep the source reduction depth. Change the spatial domain and cross a store tile.
            small = _witness_window(source, tile)
            filters, channels, *_ = source["weight"]
            window = small | {"input": [1, channels, *small["input"][-2:]],
                              "weight": [min(filters, 2 * tile[2]), channels, kh, kw]}
            if window == source:
                continue
        depth = prod(window["weight"][1:])
        bound = signed_dot_derivation(design, mapping, depth)
        if bound and bound["sum_abs_bound"] + 512 < 1 << (bound["accumulator_signed_bits"] - 1):
            seen.add(padded)
            yield window


def _writeback_shape(report, mapping, tile, *, development):
    """Maximize observed output elements per reduction step among application shapes."""
    if development:
        m, k, n = tile
        return 2 * m + 1, k, 2 * n
    candidates = (tuple(row["shape_mkn"]) for row in report["performance_candidates"].values()
                  if row["mapping"] == mapping and row.get("application_occurrences", 0) > 0)
    return max(candidates, key=lambda s: (s[0] * s[2] / s[1], s), default=tuple(tile))


def _signed_exit_inputs(depth):
    # For independent discrete uniforms in [-r,r], std(dot) = sqrt(K) * r(r+1)/3.
    # Leave room for both signs and saturation instead of collapsing every output to an endpoint.
    radius = max(1, round(sqrt(3 * 64 / sqrt(depth))))
    return -radius, radius


def _window_border(options):
    """Return the implicit zero border in PyTorch pad order, including asymmetric SAME."""
    padding = options["padding"]
    if padding == "same":
        kh, kw = options["weight"][-2:]
        dh, dw = options["dilation"]
        h, w = dh * (kh - 1), dw * (kw - 1)
        return w // 2, w - w // 2, h // 2, h - h // 2
    ph, pw = padding
    return pw, pw, ph, ph


def _window_pair(window, seed):
    """Change only where zero extension happens. Keep bias, taps and output pixels fixed."""
    import torch

    batch, channels, h, w = window["input"]
    filters, _, kh, kw = window["weight"]
    depth = kh * kw * channels
    shapes = [(batch, h, w, channels), (depth, filters)]
    image, weights, bias = _timing_inputs(seed, shapes, _signed_exit_inputs(depth), bias=filters)
    extended = torch.nn.functional.pad(image, (0, 0, *_window_border(window)))
    flags = {key: window[key] for key in ("stride", "padding", "dilation", "groups")}
    kernel = kh, kw, channels, filters
    for form, pixels, pad in (("implicit", image, flags["padding"]), ("explicit", extended, [0, 0])):
        operator = partial(packed_convolution, flags | {"padding": pad}, kernel)
        yield form, deployed(operator), (pixels, weights, bias)


def _streaming_pairs(design, report, mapping, *, holdout):
    """One paired experiment per image/filter capacity regime, with independent spatial tails."""
    binding = design.software["readout_bindings"][mapping].get("raw", {})
    if not binding.get("bias_preload"):
        return
    storage = design.software["mappings"][mapping]["operand_storage"]
    capacity = design.memory(storage)["bytes"]
    ordered = _captured_windows(design, report, mapping)
    for source in _streaming_windows(ordered, capacity):
        bound = signed_dot_derivation(design, mapping, prod(source["weight"][1:]))
        if not bound or bound["sum_abs_bound"] + 512 >= 1 << (bound["accumulator_signed_bits"] - 1):
            continue
        if not holdout:
            yield source
            continue
        # A new output row and a new output column test independent address increments.
        for axis in (2, 3):
            geometry = source["input"].copy()
            geometry[axis] += source["stride"][axis - 2]
            yield source | {"input": geometry}


def _capture_pairs(destination, design, report, mapping, *, holdout=False):
    import torch

    for window in _streaming_pairs(design, report, mapping, holdout=holdout):
        key = f"border_{mapping}_{canonical_sha256(window)[:12]}"
        cases = []
        for form, model, inputs in _window_pair(window, key):
            name = f"{key}_{form}"
            source = destination / "sources" / name
            source.mkdir(parents=True)
            golden = model(*inputs)
            if torch.equal(golden, model(*inputs[:2], torch.zeros_like(inputs[2]))):
                raise ValueError(f"{name}: bias is unobservable")
            torch.export.save(torch.export.export(model, inputs), source / "program.pt2")
            cases.append((name, source, inputs, [golden.numpy()]))
        (_, _, _, [first]), (_, _, _, [second]) = cases
        if not torch.equal(torch.from_numpy(first), torch.from_numpy(second)):
            raise ValueError(f"{key}: changing padding representation changed the output")
        yield cases, {"mapping": mapping, "window": window, "programs": [c[0] for c in cases],
                      "bias_shape": [window["weight"][0]], "border_lrtb": _window_border(window)}


def emit_window_holdout(design, report, destination):
    """Export the independent window geometry checks outside all development bundles."""
    from merlin.testgen.workload.pytorch_corpus import package_cases

    if report["design_sha256"] != design.sha256:
        raise ValueError("window holdout requires the study panel's exact design")
    destination.mkdir(parents=True, exist_ok=False)
    cases, pairs = [], []
    for mapping in dict.fromkeys(name for name, _ in _dense(design, report)):
        for pair, info in _capture_pairs(destination, design, report, mapping, holdout=True):
            cases.extend(pair)
            pairs.append(info)
    if not cases:
        raise ValueError("no captured padded windows with a bounded bias preload")
    receipt = package_cases(design, destination, cases)
    if not all(program["final_check"] for program in receipt["programs"]):
        raise ValueError("a window holdout failed its interface golden")
    panel = {"schema": SCHEMA, "target": design.name, "design_sha256": design.sha256,
             "study_panel_sha256": canonical_sha256(report), "bundle_sha256": receipt["bundle_sha256"],
             "families": {"convolution": [c[0] for c in cases]}, "window_pairs": pairs, "holdout": True}
    write_pretty_json(destination / "panel.json", panel)
    return panel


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


def _disjoint_window_boundary(options, tile, operand_rows):
    """Exercise a second output tile after the tap-wise weight panels cease to fit.

    For disjoint windows, spatial reuse across adjacent windows is impossible.
    Preserve the application channel tail and the exact tap and stride geometry.
    Bound the work by two tiles of output positions, with one extra filter
    forcing a new weight panel under the tap-wise storage model.
    """
    if _padded(options) or options["groups"] != 1:
        return None
    kernel = options["weight"][-2:]
    extent = [(w - 1) * d + 1 for w, d in zip(kernel, options["dilation"], strict=True)]
    stride = options["stride"]
    if any(step < size for step, size in zip(stride, extent, strict=True)):
        return None
    case = _witness_weight_boundary(options, tile, operand_rows)
    if case is None:
        return None
    m = tile[0]
    height, width = options["input"][-2:]
    oh = min(isqrt(m), 1 + (height - extent[0]) // stride[0])
    if oh < 1:
        return None
    ow = min(2 * m // oh, 1 + (width - extent[1]) // stride[1])
    if oh * ow <= m:
        return None
    spatial = [size + (count - 1) * step for size, count, step in zip(extent, (oh, ow), stride, strict=True)]
    result = case | {"input": [1, options["input"][1], *spatial]}
    if options["bias"] is not None:
        result["bias"] = [result["weight"][0]]
    return result if result != options else None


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

    _int_mm = torch.ops.aten._int_mm.default
    if report["design_sha256"] != design.sha256:
        raise ValueError("timing probes require the study panel's exact design")
    destination.mkdir(parents=True, exist_ok=False)
    dense = list(_dense(design, report, development=development))
    if not dense:
        raise ValueError("the design has no supported signed INT8 scaled projection")
    families = {}
    minimum_groups = {}
    cases = []

    def capture(family, name, model, shapes, operand_bounds, *, bias=0, module=None,
                repeated_rows=(), paired_with=None, module_config=None):
        inputs = _timing_inputs(paired_with or name, shapes, operand_bounds, bias=bias, repeated_rows=repeated_rows)
        with torch.no_grad():
            outputs = [value.numpy() for value in torch.utils._pytree.tree_leaves(model(*inputs))]
        if module is not None:
            model, inputs = module(*inputs[1:]), inputs[:1]
        source = destination / "sources" / name
        source.mkdir(parents=True)
        torch.export.save(torch.export.export(model, inputs), source / "program.pt2")
        if module_config is not None:
            from merlin.testgen.workload.aten_source import write_module

            write_module(model, source / "program.py", module_config)
        families.setdefault(family, []).append(name)
        cases.append((name, source, inputs, outputs))
        return model

    window_pairs = []

    def capture_convolution(mapping, options, operand_bounds, suffix="", *, module=False):
        flags = {key: options[key] for key in ("stride", "padding", "dilation", "groups")}
        name = f"conv_{mapping}_{canonical_sha256(options)[:12]}{suffix}"
        # Benchmark overlapping windows with the same signed exit as the border pairs.
        # Pointwise and disjoint projections use the scaled activation path.
        spread, scale = sqrt(prod(options["weight"][1:])), None
        if any(size > step for size, step in zip(options["weight"][-2:], options["stride"], strict=True)):
            operand_bounds = _signed_exit_inputs(prod(options["weight"][1:]))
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
        captured = capture("convolution", name, deployed(sums, scale), shapes, operand_bounds, bias=bias, module=layer)
        if module:
            _write_module(cases[-1][1], captured.sums.conv, scale=scale, relu=scale is not None)

    bounds = {}
    contracts = {row["mapping"]: row for row in report["functional_mapping_contracts"] if "tile_mkn" in row}
    tiles = {name: tuple(row["tile_mkn"]) for name, row in contracts.items()}
    for mapping, (m, k, n) in dense:
        first = mapping not in bounds
        reduction = design.numerics["reductions"][design.software["mappings"][mapping]["reduction"]]
        formats = design.numerics["formats"]
        operand = formats[reduction["operand"]]
        # readout_probes admits only a bound scaled exit returning to the operand grid.
        bounds[mapping] = signed_bounds(operand["bits"])
        shape = f"{m}x{k}x{n}"
        model = Projection(bounds[mapping], 0.5)
        capture("int8-readout", readout_name(mapping, (m, k, n)), model, [(k, n), (m, k)], bounds[mapping])
        if development and bounds[mapping] == (-128, 127):
            twin = _linear_twin(cases[-1], model.scale)
            cases.append(twin)
            families["int8-readout"].append(twin[0])
        spec = design.software["mappings"][mapping]
        if "rhs" not in spec.get("retained_inputs", ()):
            continue
        capture("shared-projection", f"shared_{mapping}_{shape}", model, [(k, n), (m, k), (m, k)], bounds[mapping])
        storage = spec["result_storage"]
        capacity = design.memory(storage)["bytes"] // design.tile_storage(mapping)["bytes"][storage]
        tile_m, tile_n, tile_k = spec["tile"]
        if first:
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
    from merlin.testgen.workload.study_residual import capture_residuals

    sources = {}
    usage = Counter()
    for mapping, operand_bounds in bounds.items():
        # Time signed clipping separately from rescaling. The application may be
        # dominated by short reductions with many outputs per issued command.
        m, k, n = _writeback_shape(report, mapping, tiles[mapping], development=development)
        if bounded_signed_dot(design, mapping, k):
            capture("int8-readout", f"saturate_{mapping}_{m}x{k}x{n}", deployed(_int_mm),
                    [(m, k), (k, n)], _signed_exit_inputs(k))
        if not development:
            # The cheapest captured tail can differ from the compact joint tail.
            for name, (m, k, n) in readout_probes(design, mapping).items():
                if name not in families["int8-readout"]:
                    capture("int8-readout", name, Projection(operand_bounds, 0.5), [(k, n), (m, k)], operand_bounds)
        sources.update(capture_blocks(design, report, mapping, tiles[mapping], operand_bounds, capture, development))
        sources.update(capture_residuals(design, report, mapping, tiles[mapping], operand_bounds, capture, development))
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
        windows = list(_convolutions(design, report, mapping))
        if pair := _readout_pair(design, mapping, windows, tiles[mapping], development=development):
            window, runs = pair
            flags = {key: window[key] for key in ("stride", "padding", "dilation", "groups")}
            batch, channels, height, width = window["input"]
            filters, _, kh, kw = window["weight"]
            operator = partial(packed_convolution, flags, (kh, kw, channels, filters))
            shapes = [(batch, height, width, channels), (kh * kw * channels, filters)]
            scale = 3 * 64 / (operand_bounds[1] ** 2 * sqrt(kh * kw * channels))
            grouped = tuple((width, scale / (1 + i % 2)) for i, width in enumerate(runs))
            base = f"window_{mapping}_{canonical_sha256(window)[:12]}"
            for label, gain in (("uniform", scale), ("grouped", grouped)):
                capture("convolution", f"{base}_{label}", deployed(operator, gain),
                        shapes, operand_bounds, bias=filters, paired_with=base)
        for window in _saturating_windows(design, mapping, windows, tiles[mapping], development=development):
            flags = {key: window[key] for key in ("stride", "padding", "dilation", "groups")}
            batch, channels, height, width = window["input"]
            filters, _, kh, kw = window["weight"]
            depth = kh * kw * channels
            operator = partial(packed_convolution, flags, (kh, kw, channels, filters))
            capture("convolution", f"saturate_window_{mapping}_{canonical_sha256(window)[:12]}",
                    deployed(operator), [(batch, height, width, channels), (depth, filters)],
                    _signed_exit_inputs(depth), bias=filters, paired_with=f"saturate_window_{mapping}")
        for original in windows:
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
        if not development:
            paired = False
            for pair, info in _capture_pairs(destination, design, report, mapping):
                cases.extend(pair)
                families.setdefault("convolution", []).extend(info["programs"])
                window_pairs.append(info)
                paired = True
            if not paired:
                capacity = design.memory(storage)["bytes"]
                for window in _streaming_windows(_captured_windows(design, report, mapping), capacity):
                    if window not in windows:
                        capture_convolution(mapping, window, operand_bounds, suffix="_batch")
        if development:
            rows = design.memory(storage)["rows"]
            for original in windows:
                if boundary := _disjoint_window_boundary(original, tiles[mapping], rows):
                    capture_convolution(mapping, boundary, operand_bounds, suffix="_module", module=True)
    receipt = package_cases(design, destination, cases)
    if not all(program["final_check"] for program in receipt["programs"]):
        raise ValueError("a performance probe failed its interface golden")
    panel = {"schema": SCHEMA, "target": design.name, "design_sha256": design.sha256,
             "study_panel_sha256": canonical_sha256(report), "bundle_sha256": receipt["bundle_sha256"],
             "families": {name: cases for name, cases in families.items() if cases},
             "minimum_groups": minimum_groups}
    for family, names in families.items():
        matched = {sources[name].get("site_group", sources[name]["source_sha256"]): sources[name]["occurrences"]
                   for name in names if name in sources}
        if matched:
            usage[family] = sum(matched.values())
    panel["application_occurrences"] = {k: v for k, v in usage.items() if k in families}
    panel["sources"] = sources
    if window_pairs:
        panel["window_pairs"] = window_pairs
    if development:
        panel["development"] = True
    write_pretty_json(destination / "panel.json", panel)
    return panel
