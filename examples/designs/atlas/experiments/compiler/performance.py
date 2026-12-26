"""Capture hardware-sized timing probes or evaluate a separate FP32 application."""

import argparse
import itertools
import json
import math
import os
import runpy
from pathlib import Path

import numpy as np

from merlin.common.digest import sha256_file, write_pretty_json
from merlin.common.paths import module_source_path
from merlin.compiler.interface.tiles import reference_recipe
from merlin.compiler.pipeline import lower, selected_plan, write
from merlin.contracts import load_design
from merlin.contracts.numerics.recipes import scaled_recipe
from merlin.testgen.quantization.authored import capture_tiles, convert_tiles
from merlin.testgen.quantization.floating import view_dtype, write_capture
from merlin.testgen.workload.study_geometry import shape_probes
from merlin.testgen.workload.study_panel import (
    live_products,
    plan,
    synthetic_cases,
    timing_geometry,
    window_indices,
    window_macs,
)
from merlin.verification.design_reference import (
    bf16_tree32_q12,
    check_scaled_tile,
    scaled_fp8,
)

ATLAS = Path(__file__).resolve().parents[2]
MAPPING = "mxu1_matmul"


def configure_replay(captures):
    """Match model2MLIR capture and the upstream corpus CLI before importing Torch."""
    profiles = {json.loads((path / "bundle.json").read_text())["environment"]["cpu_capability"] for path in captures}
    if len(profiles) != 1:
        raise ValueError("all workload captures must use the same ATen CPU capability")
    profile, = profiles
    os.environ.setdefault("ATEN_CPU_CAPABILITY", profile)
    import torch

    if torch.backends.cpu.get_cpu_capability().lower() != profile:
        raise ValueError(f"replay these captures with ATEN_CPU_CAPABILITY={profile}")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def _encode(design, source, lhs, rhs, role, input_peak=None):
    """Independent scale observation on the source matrices, before cropping or padding."""
    limit = design.reduction_policy(MAPPING)["encoding"]["finite_max"]
    if role in ("qk", "pv"):
        rule = source["probability" if role == "pv" else "qkv"]
        return scaled_fp8(lhs, limit, rule=rule), scaled_fp8(rhs.T, limit, rule=source["qkv"])
    if role == "conv":
        # im2col is W @ columns. Only a linear groups activation rows.
        groups = source["tile_mnk"][0] if source["weight_rows"] else None
        return (scaled_fp8(lhs, limit, rows=groups, rule=source["weight_rule"]),
                scaled_fp8(rhs.T, limit, rule=source["activation_rule"],
                           input_peak=input_peak if source["activation"] == "static" else None))
    return (scaled_fp8(lhs, limit, rows=source["activation_rows"], rule=source["activation_rule"]),
            scaled_fp8(rhs.T, limit, rows=source["weight_rows"], rule=source["weight_rule"]))


def _scaled_tiles(design, directory, model, args, rule, *, count, **options):
    import torch

    factors = []

    def observe(node, operands, _kwargs):
        # Capture the authored scale, whether a calibrated constant or computed at runtime.
        if node.target != torch.ops.aten.mul.Tensor:
            return
        value = node.args[0]
        if (isinstance(value, torch.fx.Node) and value.target == torch.ops.aten.to.dtype
                and value.args[0].target == torch.ops.merlin_contract.tile.default):
            factors.append(float(operands[1]))

    tiles, (result,) = capture_tiles(design, MAPPING, directory, model, args, rule, count=count,
                                     observe=observe, **options)
    return tiles, result, factors


def _windows(design, directory, quantizer, lhs, rhs, rows, columns, source, role, input_peak):
    """Retain whole-parent statistics and full K even for a tail window."""
    import torch

    m, n, _ = source["tile_mnk"]
    a, b = (torch.from_numpy(v.copy()) for v in (lhs, rhs))
    args = (a[rows.start*m:rows.stop*m].clone(),
            b[:, columns.start*n:columns.stop*n].clone(memory_format=torch.contiguous_format))
    # A panel-aligned slice contains its own complete weight groups.
    calibration = [a, b]
    if source["weight_rows"]:
        index = 0 if role == "conv" else 1
        calibration[index] = args[index]
    if role == "conv" and source["activation"] == "static" and input_peak is not None:
        calibration[1] = torch.tensor(input_peak)
    rule = quantizer(MAPPING, calibration_inputs=calibration, recipe=source["recipe"], role=role)

    class Product(torch.nn.Module):
        def forward(self, x, w):
            return x @ w

    tiles, result, factors = _scaled_tiles(design, directory, Product(), args, rule, count=1)
    if len(factors) != len(rows) * len(columns):
        raise ValueError("expected one authored scale per final tile")
    return tiles, result, factors


def _live_window(a, w, m, n, *, complete=False, reuse_rows=False, reuse_columns=False):
    """Check the actual packed rows and columns, ignoring the sign bit of zero."""
    if complete:
        return bool(((a & 0x7f).any(axis=0) & (w & 0x7f).any(axis=0)).any())
    rows = window_indices(len(a), m, reuse=reuse_rows)
    cols = window_indices(len(w), n, reuse=reuse_columns)
    # A live neighbor must not hide a completely zero tail.
    left = [(a[i*m:(i+1)*m] & 0x7f).any(axis=0) for i in rows]
    right = [(w[j*n:(j+1)*n] & 0x7f).any(axis=0) for j in cols]
    return all((x & y).any() for x in left for y in right)


def _capture(design, directory, name, pairs, quantizer, *, recipe=None, role=None, input_peaks=None,
             complete=False, reuse_rows=False, reuse_columns=False, stored_weights=(), scale_budget=0):
    """Bind the observed PyTorch operands once per SSA edge. Restore only after the last K panel."""
    import torch
    from m2m.contract_tile import tile

    scales = scaled_recipe(design, MAPPING, recipe=recipe)
    tile_recipe = reference_recipe(design, MAPPING)
    identity = design.name, MAPPING, design.sha256, tile_recipe["contract_sha256"]
    m, n, k = design.software["mappings"][MAPPING]["tile"]
    arguments, chains, readouts, windows = [], [], [], []
    scale_groups, scale_ids, factors = {}, [], []
    panels = {}
    resident = set()

    def bind(key, observed):
        if key not in panels:
            start = len(arguments)
            packed = torch.from_numpy(observed).view(torch.float8_e4m3fn)
            arguments.extend(x.contiguous() for x in packed.split(k, 1))
            panels[key] = range(start, len(arguments))
        return panels[key]

    def padded(value, i, step):
        panel = value[i*step:(i+1)*step]
        return np.pad(panel, ((0, step - len(panel)), (0, -panel.shape[1] % k)))

    left = pairs[0][0]
    row_ids = window_indices(left.shape[0], m, complete=complete, reuse=reuse_rows)
    restored = np.empty((left.shape[0], pairs[0][1].shape[1]), np.float32) if complete else None
    for index, (lhs, rhs) in enumerate(pairs):
        if not np.array_equal(left, lhs):
            raise ValueError("the source does not have identical shared activations")
        col_ids = window_indices(rhs.shape[1], n, complete=complete, reuse=reuse_columns)
        # An im2col activation uses one live exponent over all spatial positions.
        full = role == "conv" and scales["activation_rows"]
        exported = window_indices(rhs.shape[1], n, complete=True) if full else col_ids
        peak = input_peaks[index] if input_peaks else None
        tiles, output, observed_scales = _windows(design, directory / "pytorch" / str(index), quantizer,
                                                 lhs, rhs, row_ids, exported, scales, role, peak)
        depth = (lhs.shape[1] + k - 1) // k
        if len(tiles) != depth * len(row_ids) * len(exported):
            raise ValueError("authored product changed the logical tile grid")
        (a, sa), (w, sw) = _encode(design, scales, lhs, rhs, role, peak)
        if not _live_window(a, w, m, n, complete=complete, reuse_rows=reuse_rows, reuse_columns=reuse_columns):
            raise ValueError(f"{name}: sampled FP8 inputs have no common nonzero reduction lane")
        for i, j in itertools.product(row_ids, col_ids):
            ai, wi = i if len(sa) > 1 else 0, j if len(sw) > 1 else 0
            exponents = [sa[ai], sw[wi]]
            r, c = row_ids.index(i), exported.index(j)
            p = r * len(exported) + c
            factor = observed_scales[p]
            if factor != 2. ** sum(exponents):
                raise ValueError("authored multiplier differs from the independent scale")
            # Equal factors from distinct products stay independent.
            group = index, ai, wi
            if group not in scale_groups:
                scale_groups[group] = len(factors)
                factors.append(factor)
            scale_ids.append(scale_groups[group])
            observed = tiles[p*depth:(p+1)*depth]
            (activation, weight), words, restored_tile = check_scaled_tile(
                observed, padded(a, i, m), padded(w, j, n), k, sum(exponents))
            a_ids = bind(("lhs", i), activation)
            w_ids = bind((index, j), weight)
            if stored_weights and stored_weights[index]:
                resident.update(a_ids if role == "conv" else w_ids)
            chains.append(list(zip(a_ids, w_ids, strict=True)))
            readouts.append((words, restored_tile.view(np.uint16)))
            rows = [i*m, min((i+1)*m, lhs.shape[0])]
            cols = [j*n, min((j+1)*n, rhs.shape[1])]
            restored_window = restored_tile[:rows[1]-rows[0], :cols[1]-cols[0]]
            result = output[r*m:(r+1)*m, c*n:(c+1)*n]
            if result.tobytes() != restored_window.tobytes():
                raise ValueError("authored scale restoration differs from the independent BF16 reference")
            if complete:
                restored[slice(*rows), slice(*cols)] = restored_window
            windows.append({"rows": rows, "columns": cols, "logical_k": lhs.shape[1],
                            "padded_k": activation.shape[1], "exponents": exponents})

    # A broadcast column occupies two planes. Keep the whole image unscaled
    # if any factor would require scaling up or a subnormal BF16 operand.
    scale_bytes = len(factors) * 2 * m * n
    restore = scale_bytes <= scale_budget and all(torch.finfo(torch.bfloat16).tiny <= f <= 1 for f in factors)
    scale_base = len(arguments)
    if restore:
        arguments.extend(torch.full((n,), f, dtype=torch.bfloat16) for f in factors)
        if role not in ("qk", "pv") and scales["activation"] == "static" and stored_weights:
            resident.update(scale_base + slot for (index, _, _), slot in scale_groups.items() if stored_weights[index])
    expected = tuple(torch.from_numpy(scaled if restore else raw).view(torch.bfloat16) for raw, scaled in readouts)

    class Products(torch.nn.Module):
        def forward(self, *args):
            outputs = []
            for chain, group in zip(chains, scale_ids, strict=True):
                partial = None
                for a, w in chain:
                    partial = tile(args[a], args[w], *identity, partial)
                if restore:
                    partial = (partial.float() * args[scale_base + group].float()).bfloat16()
                outputs.append(partial)
            return tuple(outputs)

    tiles, retained = _place(design, directory, name, Products(), tuple(arguments), expected, len(chains), restore)
    return {"program": name, "windows": windows, "tiles": tiles, "useful_macs": window_macs(windows),
            "retained": retained, "role": role, "restored": restore, "scale_bytes": scale_bytes if restore else 0,
            "resident_inputs": sorted(resident)}, restored


def source_mask(inputs, replay, shape, width):
    """Admit a live boolean or additive attention mask. Preserve the source scale."""
    import torch

    if len(inputs) != 1:
        raise ValueError("expected one live attention mask")
    mask, = inputs
    mask = mask[(0,) * (mask.ndim - 2)]
    if mask.dtype != np.bool_:
        if mask.dtype != np.float32 or not np.all((mask == 0) | (mask <= np.finfo(np.float32).min)):
            raise ValueError("expected a boolean or zero/negative-infinity attention mask")
        mask = mask == 0
    mask = np.broadcast_to(mask, shape)
    # A nonconstant probe distinguishes a missing scale even on zero-valued source scores.
    probe = np.random.default_rng(0).standard_normal(shape, dtype=np.float32)
    logits = np.where(mask, probe * (1 / math.sqrt(width)), -np.inf)
    expected = torch.from_numpy(logits).softmax(-1).numpy()
    np.testing.assert_allclose(replay(probe), expected, rtol=1e-5, atol=1e-7, equal_nan=False)
    return mask


def capture_head(design, directory, name, quantizer, recipe, q, kt, v, mask):
    """Only packed Q, K, V, mask and two scale columns cross the input boundary."""
    import torch
    from m2m.contract_tile import tile

    from merlin.compiler.quantization.scaled import _pack, tree_softmax
    from merlin.verification.numerical import FloatPolicy, compare
    from merlin.verification.tile import exact_words

    rows, width = q.shape
    keys, channels = v.shape
    scale = 1 / math.sqrt(width)
    if type(recipe["probability"]) is not int:
        raise ValueError("connected attention requires a fixed probability exponent")
    if (recipe.get("softmax") != "bf16_tree32_q12" or recipe["tile_mnk"] != [32, 32, 32]
            or kt.shape != (width, keys) or mask.shape != (rows, keys) or mask.dtype != np.bool_
            or not mask.any(axis=1).all() or not math.log2(scale).is_integer()):
        raise ValueError("expected tree32 attention with a power-of-two scale and at least one key per row")

    class Head(torch.nn.Module):
        def forward(self, query, key_t, value, keep):
            scores = torch.where(keep, (query @ key_t) * scale, torch.finfo(query.dtype).min)
            return scores.softmax(-1) @ value

    inputs = tuple(torch.from_numpy(x.copy()) for x in (q, kt, v, mask))
    rule = quantizer(MAPPING, calibration_samples=[], recipe=recipe["recipe"])
    tiles, actual, scales = _scaled_tiles(design, directory / "pytorch", Head(), inputs, rule, count=3,
                                          decompositions={"aten.view.dtype": view_dtype})
    sites = json.loads((directory / "pytorch/annotations.json").read_text())
    if [(s.get("role"), s.get("quantization")) for s in sites] != [(r, recipe) for r in ("qk", "softmax", "pv")]:
        raise ValueError("authored attention differs from the selected numerical recipe")
    observed = iter(tiles)
    multipliers = iter(scales)

    def padded(x, *, repeat=False):
        full = np.pad(x, ((0, -len(x) % 32), (0, -x.shape[1] % 32)))
        if repeat:
            full[len(x):] = full[0]
        return full

    def product(lhs, rhs, role):
        (a, (sa,)), (w, (sw,)) = _encode(design, recipe, lhs, rhs, role)
        a, w = padded(a), padded(w)
        out = np.empty((len(a), len(w)), np.float32)
        for i in range(0, len(a), 32):
            for j in range(0, len(w), 32):
                if next(multipliers, None) != 2. ** (sa + sw):
                    raise ValueError("authored attention scale differs from the independent scale")
                chain = [next(observed) for _ in range(a.shape[1] // 32)]
                _, _, result = check_scaled_tile(chain, a[i:i+32], w[j:j+32], 32, sa + sw)
                out[i:i+32, j:j+32] = result
        return a, w, 2. ** (sa + sw), out[:len(lhs), :rhs.shape[1]]

    a, k, qk, scores = product(q, kt, "qk")
    probs = bf16_tree32_q12(scores * scale, mask)
    _, w, pv, expected = product(probs, v, "pv")
    if next(observed, None) is not None or next(multipliers, None) is not None or not exact_words(actual, expected):
        raise ValueError("authored attention differs from the independent BF16 reference")
    accuracy = compare(expected, Head()(*inputs).numpy(), FloatPolicy())
    factors = qk * scale, pv
    if not all(torch.finfo(torch.bfloat16).tiny <= f <= 1 for f in factors):
        raise ValueError("attention requires normal, non-increasing scale factors")

    # Repeat a real query for padded rows. Padded keys must never enter the denominator.
    def blocks(x):
        return x.reshape(len(x)//32, 32, -1, 32).transpose(0, 2, 1, 3).copy()

    arguments = []

    def bind(x, dtype):
        grid = blocks(x)
        start = len(arguments)
        arguments.extend(torch.from_numpy(b).view(dtype) for b in grid.reshape(-1, 32, 32))
        return np.arange(start, len(arguments)).reshape(grid.shape[:2]).tolist()

    a[rows:] = a[0]
    query, key, value = (bind(x, torch.float8_e4m3fn) for x in (a, k, w))
    keep = torch.from_numpy(np.where(padded(mask, repeat=True), np.inf, -np.inf)).bfloat16()
    masks = bind(keep.view(torch.uint16).numpy(), torch.bfloat16)
    arguments.extend(torch.full((32,), f, dtype=torch.bfloat16) for f in factors)
    identity = design.name, MAPPING, design.sha256, reference_recipe(design, MAPPING)["contract_sha256"]

    class PackedHead(torch.nn.Module):
        def forward(self, *args):
            def dot(lhs, rhs, factor):
                result = None
                for x, y in zip(lhs, rhs, strict=True):
                    result = tile(x, args[y], *identity, result)
                return (result.float() * factor.float()).bfloat16()

            outputs = []
            for row, limits in zip(query, masks, strict=True):
                lhs = [args[i] for i in row]
                logits = [torch.minimum(dot(lhs, col, args[-2]), args[limit])
                          for col, limit in zip(key, limits, strict=True)]
                probabilities = tree_softmax(torch.cat(logits, 1), -1)
                panels = _pack(probabilities, recipe["probability"]).split(32, 1)
                outputs.extend(dot(panels, col, args[-1]) for col in value)
            return tuple(outputs)

    outputs = blocks(padded(expected, repeat=True)).reshape(-1, 32, 32)
    goldens = tuple(torch.from_numpy(x).bfloat16() for x in outputs)
    chains = len(query) * (len(key) + len(value))
    count, retained = _place(design, directory, name, PackedHead(), tuple(arguments), goldens, chains, True, sites=sites)
    scale_bytes = len(factors) * 32 * 32 * 2
    size = sum(x.numel() * x.element_size() for x in (*arguments[:-2], *goldens))
    return {"program": name, "role": "attention", "shape": [rows, width, keys, channels],
            "useful_macs": rows * keys * (width + channels),
            "tiles": count, "retained": retained, "restored": True, "scale_bytes": scale_bytes,
            "payload_bytes": size + scale_bytes, "resident_inputs": [],
            "fp32_comparison": {k: accuracy[k] for k in ("cosine", "rel_l2", "max_abs")}}


def _place(design, directory, name, model, args, expected, chains, restore, *, sites=()):
    """Place the checked packed program and select its in-order K continuations."""
    import torch

    tile_recipe = reference_recipe(design, MAPPING)
    exported = torch.export.export(model, args)
    converted = convert_tiles(exported, args, sites=sites, decompositions={"aten.view.dtype": view_dtype})
    for actual, golden in zip(exported.module()(*args), expected, strict=True):
        if not torch.equal(actual.view(torch.uint16), golden.view(torch.uint16)):
            raise ValueError(f"{name} differs from the independent BF16 reference")
    bundle = directory / "bundle"
    write_capture(bundle, name, converted, expected, recipe=tile_recipe, export=exported)
    placement = {"schema": "merlin.plan", "placement": {"automatic": {}}}
    ordered = None
    if restore:
        placement["placement"]["execution"] = "ordered"
        ordered = {design.name: [MAPPING]}
    source, = lower(bundle, [design], placement, tile_recipe=tile_recipe, ordered_mappings=ordered)
    search = source.dispatch_search
    edges = [e["id"] for e in search["tile_reuse_candidates"] if e["kind"] == "retain_rounded_partial"]
    if len(edges) != search["bound_tile_count"] - chains:
        raise ValueError("missing a legal rounded continuation")
    # A fixed residency request, never a claim of measured optimality.
    selected = selected_plan(placement, [search])
    if edges:
        selected["placement"]["automatic"]["tile_reuse"][search["program_key"]] = edges
        source, = lower(bundle, [design], selected, tile_recipe=tile_recipe, ordered_mappings=ordered)
    if restore and source.placement["dispatches"] != search["bound_tile_count"] + chains:
        raise ValueError("scale restoration was not placed after every K chain")
    write([source], directory / "placed", selected)
    return search["bound_tile_count"], len(edges)


def _shapes(design, geometry):
    """Exercise operand reuse, storage limits, rounded handoffs and a shared scale."""
    m, k, n = geometry["tile_mkn"]
    constants = design.configuration["constants"]
    acc, slots = constants["ACCUMULATORS"], constants["WEIGHT_SLOTS"]
    channels = constants["DMA_CHANNELS"]
    bank = constants["VMEM_BANK_BYTES"] // (m * k)
    # Each K panel requires an activation and a weight. One more pair than fits in the MREG file.
    shapes = {
        "reduction": (m, (constants["MREGS"] // 2 + 1) * k, n),
        "shared_lhs": (m, channels * k, acc * n),
        "shared_rhs_tail": (acc * m - 1, (channels - 1) * k + 1, n - 1),
        "dma_wrap": (2 * acc * m, slots * k, (channels + 1) * n),
        "bank_capacity": (m, (bank + 1) * k, n),
        "partial": (m, k + 1, n),
        # Two live operands and one shared BF16 scale, one column group per VMEM bank.
        "scaled": (acc * m, slots * k, constants["VMEM_BANKS"] * n),
        # Keeping one row of BF16 results live would occupy every physical bank pair.
        "pair_pressure": (acc * m, slots * k, (constants["MREG_BANKS"] // 2) * n),
    }
    # Reserve distinct padded programs, including more live outputs than accumulators.
    heldout = {
        "grid_tail": (m + 1, slots * k - 1, (channels + 1) * n - 1),
        "odd_rows": ((acc + 1) * m, (2 * channels + 1) * k, n),
    }
    cases = synthetic_cases(geometry, {**shapes, **heldout})
    # Each scaled grid shares one expanded BF16 column across all readouts.
    for name in ("scaled", "dma_wrap", "pair_pressure", "grid_tail"):
        cases[name]["role"] = "qk"
        cases[name]["padded_storage_bytes"] += 2 * m * n
        if cases[name]["padded_storage_bytes"] > geometry["storage_bytes"]:
            raise ValueError(f"{name} exceeds the verified storage capacity")
    return ({key: cases[key] for key in shapes}, {key: cases[key] for key in heldout})


def _operands(shape, tile_k, rng):
    m, k, n = shape
    a = rng.standard_normal((m, k), dtype=np.float32)
    w = rng.standard_normal((k, n), dtype=np.float32)
    if k > 2 * tile_k:
        # 256 + 1 is a BF16 tie. Rounding each panel before cancellation gives zero, not one.
        a[0] = w[:, 0] = 0
        a[0, :3 * tile_k:tile_k] = 16
        w[:3 * tile_k:tile_k, 0] = (16, 1 / 16, -16)
    return a, w


def _write_study(destination, panel, programs, checks):
    if any(not 0 < p["useful_macs"] <= p["tiles"] * math.prod(panel["tile_mkn"]) for p in programs):
        raise ValueError("sampled MACs exceed the selected dense tile grid")
    if "source_product_macs" in panel:
        panel["sampled_product_macs"] = sum(p["useful_macs"] for p in programs)
    write_pretty_json(destination / "study.json", panel)
    write_pretty_json(destination / "timing.json", {
        "schema": "merlin.tile_timing.v1", "source_checks": checks, "programs": programs,
        "reference_sha256": sha256_file(module_source_path("merlin.verification.design_reference")),
        "timing_scope": "device",
        "study_panel_sha256": sha256_file(destination / "study.json"),
    })
    cases = []
    for row in programs:
        name = row["program"]
        root = destination / name
        placed = root / "placed"
        options = {k: row[k] for k in ("score_group", "resident_inputs", "soc_probe", "useful_macs") if k in row}
        options["plan"] = placed / "selected-plan.json"
        cases.append((name, placed / name / "interface.mlir", root / "bundle", name, options))
    return cases


def _sweep(geometry):
    """Retain distinct logical tail cases even when their physical padded grid is identical."""
    tile = geometry["tile_mkn"]
    shapes = dict(shape_probes(tile, tile))
    shapes[tile] = "aligned"
    shapes[tuple(t + i for i, t in enumerate(tile, 1))] = "joint:mkn:tail"
    named = {"sweep_" + "x".join(map(str, shape)): shape for shape in shapes}
    cases = synthetic_cases(geometry, named, distinct_grids=False)
    for row in cases.values():
        row["obligation"] = shapes[row["shape_mkn"]]
    return cases


def emit_synthetic(design, facts, destination, seed, quantizer, *, panel="development", recipe=None):
    """Generate a fixed panel from the machine. No application shapes or tensors are inputs."""
    geometry = timing_geometry(design, facts, MAPPING, commands=ATLAS / "cca.json")
    m, _, n = geometry["tile_mkn"]
    if panel == "sweep":
        cases = _sweep(geometry)
    else:
        development, unseen = _shapes(design, geometry)
        cases = unseen if panel == "heldout" else development
    destination.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(seed)
    programs = []
    # Rank full tiles ahead of their padded controls. Each physical grid gets one timing vote.
    scored = {}
    for name, row in sorted(cases.items(), key=lambda item: np.prod(item[1]["shape_mkn"]), reverse=True):
        scored.setdefault(row["grid_mkn"], name)
    for name, row in cases.items():
        pair = _operands(row["shape_mkn"], geometry["tile_mkn"][1], rng)
        role = row.get("role")
        record, _ = _capture(design, destination / name, name, [pair], quantizer, recipe=recipe, complete=True,
                             stored_weights=(role is None,), role=role, scale_budget=2 * m * n if role else 0)
        if record["tiles"] != row["cost"]:
            raise ValueError("placed tile count differs from the synthetic grid")
        if role and not record["restored"]:
            raise ValueError("the synthetic scale probe needs a legal BF16 exit")
        if name in ("scaled", "shared_lhs"):
            record["soc_probe"] = True
        if name in scored.values() and not role and name not in ("bank_capacity", "partial"):
            record["score_group"] = name
        programs.append(record)
    panel = {**geometry, "source": "synthetic", "seed": seed, "performance_candidates": cases, "kind": panel}
    panel["quantization"] = scaled_recipe(design, MAPPING, recipe=recipe)
    if "softmax" in panel["quantization"] and panel["kind"] != "sweep":
        # Force both a cross-panel reduction and a masked tail. Change the grid after selection.
        rows, keys = (m + 1, 3 * n + 1) if panel["kind"] == "heldout" else (m, 2 * n - 1)
        width = 2 * geometry["tile_mkn"][1]
        q, kt, v = (rng.standard_normal(shape, dtype=np.float32)
                    for shape in ((rows, width), (width, keys), (keys, width)))
        mask = rng.random((rows, keys)) > .2
        mask[:, -1] = True
        # Thirty equal logits distinguish the BF16 reciprocal from correctly rounded FP32.
        q[0] = 0
        mask[0] = np.arange(keys) < n - 2
        head = capture_head(design, destination / "attention", "attention", quantizer,
                            panel["quantization"], q, kt, v, mask)
        if head["payload_bytes"] > geometry["storage_bytes"]:
            raise ValueError("connected attention exceeds the verified storage capacity")
        cases["attention"] = {"role": "attention", "source_shapes_mkn": [[rows, width, keys], [rows, keys, width]],
                              "padded_storage_bytes": head["payload_bytes"], "cost": head["tiles"]}
        programs.append({**head, "score_group": "attention", "soc_probe": True})
    probes = _write_study(destination, panel, programs, {})
    if "partial" in cases:
        # The same two-panel source also has a legal cut at its rounded BF16 result.
        root = destination / "partial"
        baseline = {"schema": "merlin.plan", "placement": {"automatic": {}}}
        separate, = lower(root / "bundle", [design], baseline, tile_recipe=reference_recipe(design, MAPPING))
        edge, = separate.dispatch_search["tile_reuse_candidates"]
        if edge["kind"] != "retain_rounded_partial" or separate.dispatch_search["bound_tile_count"] != 2:
            raise ValueError("partial comparison requires one two-panel reduction")
        write([separate], root / "reload", baseline)
        probes.append(("reload", root / "reload/partial/interface.mlir", root / "bundle", "partial",
                       {"plan": root / "reload/selected-plan.json", "useful_macs": math.prod(cases["partial"]["shape_mkn"])}))
    return probes


def emit_workload(design, facts, bundle, destination, quantizer, *, prefix="", recipe=None):
    """Select application windows for evaluation after compiler selection."""
    panel, capture, prepared = plan(design, facts, bundle, MAPPING, commands=ATLAS / "cca.json")
    if panel["performance_cover"]["uncovered"]:
        raise ValueError(f"incomplete performance cover: {panel['performance_cover']['uncovered']}")
    selected = panel["performance_cover"]["selected"]
    m, _, n = panel["tile_mkn"]

    panel["quantization"] = scaled_recipe(design, MAPPING, recipe=recipe)

    def live(lhs, rhs, *, role, input_peak, **window):
        (a, _), (w, _) = _encode(design, panel["quantization"], lhs, rhs, role, input_peak)
        return _live_window(a, w, m, n, **window)

    operands, bridges, checks = live_products(panel, capture, prepared, live=live)
    panel["pytorch_sources"] = {p.name: p.file_sha256("source.pt2") for p in capture.programs}
    destination.mkdir(parents=True, exist_ok=False)
    programs = []
    for i, key in enumerate(selected):
        name = f"{prefix}perf_{i}"
        row = panel["performance_candidates"][key]
        pairs = [operands[row["program"], op] for op in row["source_operations"]]
        roles = row["product_roles"]
        budget = panel["storage_bytes"] - row["window_bytes"]
        if key in bridges and "softmax" in panel["quantization"]:
            if roles != ["qk", "pv"]:
                raise ValueError("expected two connected attention products")
            replay, inputs = bridges[key]
            (q, kt), (probabilities, v) = pairs
            mask = source_mask(inputs, replay, probabilities.shape, q.shape[1])
            head = capture_head(design, destination / name, name, quantizer, panel["quantization"], q, kt, v, mask)
            row["host_boundary"] = False
            rows = [head]
        elif key in bridges:
            # Materialize one complete head. Preserve the original mask, scaling and softmax.
            names = [f"{name}_left", f"{name}_right"]
            first, scores = _capture(design, destination / names[0], names[0], pairs[:1],
                                     quantizer, recipe=recipe, role=roles[0], complete=True, scale_budget=budget)
            replay, _ = bridges[key]
            activation = replay(scores)
            second, _ = _capture(design, destination / names[1], names[1], [(activation, pairs[1][1])],
                                 quantizer, recipe=recipe, role=roles[1], complete=True, scale_budget=budget)
            rows = [first, second]
        else:
            if len(set(roles)) != 1:
                raise ValueError("shared inputs require compatible quantization roles")
            probe, _ = _capture(design, destination / name, name, pairs, quantizer, recipe=recipe, role=roles[0],
                                input_peaks=row.get("input_peaks"), reuse_rows=row["reuse_rows"],
                                reuse_columns=row["reuse_columns"],
                                stored_weights=row["stored_weights"], scale_budget=budget)
            rows = [probe]
        if rows[0]["role"] == "attention":
            row["window_bytes"] = rows[0]["payload_bytes"]
        else:
            row["window_bytes"] += max(case["scale_bytes"] for case in rows)
        if row["window_bytes"] > panel["storage_bytes"]:
            raise ValueError("workload window exceeds the verified storage capacity")
        if sum(case["tiles"] for case in rows) != row["cost"]:
            raise ValueError("placed tile count differs from the selected workload window")
        programs.extend({**case, "score_group": prefix + key} for case in rows)
    return _write_study(destination, panel, programs, checks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--facts", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--oot", type=Path, required=True, help="prepared OOT with the generated TorchAO hook")
    parser.add_argument("--recipe", help="MXU1 scale recipe from the numerical spec")
    args = parser.parse_args()
    configure_replay([args.bundle])
    quantizer = runpy.run_path(str(args.oot / "frontend/torchao_quantizer.py"))["quantizer"]
    cases = emit_workload(load_design(ATLAS / "spec"), args.facts, args.bundle, args.out, quantizer, recipe=args.recipe)
    print(f"{len(cases)} checked device programs in {args.out}")
