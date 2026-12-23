"""Capture hardware-sized timing probes or evaluate a separate FP32 application."""

import argparse
import itertools
import json
import os
import runpy
from pathlib import Path

import numpy as np

from merlin.common.digest import sha256_file, write_pretty_json
from merlin.compiler.interface.tiles import reference_recipe
from merlin.compiler.pipeline import lower, selected_plan, write
from merlin.contracts import load_design
from merlin.testgen.quantization.floating import write_capture
from merlin.testgen.workload.study_geometry import shape_probes
from merlin.testgen.workload.study_panel import (
    live_products,
    plan,
    synthetic_cases,
    timing_geometry,
    window_indices,
)

ATLAS = Path(__file__).resolve().parents[2]
MAPPING = "mxu1_matmul"
# Standalone numerical sources from atlas-torchao@6400f1258dadc7c14ce623320062adda42cd826f.
ENCODING = "3d9c8c4284121c6f8b71b75643619b61669796597112cd1969173223eedea470"
DOT = "68eebd2333ce30c6cc29d9a02308e37ee98646a7fc1941d70e88c3e015e525a9"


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


def _reference(source, digest):
    root = os.environ.get("ATLAS_TORCHAO_ROOT")
    if not root:
        raise ValueError("set ATLAS_TORCHAO_ROOT to the reviewed atlas-torchao checkout")
    path = Path(root) / "src" / source
    if sha256_file(path) != digest:
        raise ValueError(f"{source} differs from the pinned Atlas reference")
    return runpy.run_path(str(path))


def _references():
    return (_reference("reference/ref_numerics.py", ENCODING)["quantize"],
            _reference("mxu/accum_torch.py", DOT)["ipt_linear_bits"])


def _restore(raw, exponents):
    import torch

    value = raw.float().mul(2. ** sum(exponents)).bfloat16()
    nonzero = raw != 0
    if not value.isfinite().all() or (value[nonzero].abs() < torch.finfo(torch.bfloat16).tiny).any():
        raise ValueError("scale restoration exceeds the finite normal BF16 domain")
    return value.float().numpy()


def _windows(design, directory, quantizer, lhs, rhs, rows, columns):
    """Calibrate the full parent, then export the requested output windows at full logical K."""
    import torch
    from torch.nn.functional import pad

    from merlin.testgen.quantization.authored import capture_tiles

    m, n, _ = design.software["mappings"][MAPPING]["tile"]
    a, b = (torch.from_numpy(v.copy()) for v in (lhs, rhs))
    calibration = (a if len(a) >= m else pad(a, (0, 0, 0, m - len(a))),
                   b if b.shape[1] >= n else pad(b, (0, n - b.shape[1])))
    rule = quantizer(MAPPING, calibration_inputs=calibration)
    args = (a[rows.start*m:rows.stop*m].clone(),
            b[:, columns.start*n:columns.stop*n].clone(memory_format=torch.contiguous_format))

    class Windows(torch.nn.Module):
        def forward(self, x, w):
            x = pad(x, (0, 0, 0, -x.shape[0] % m))
            w = pad(w, (0, -w.shape[1] % n))
            return tuple(x[i:i+m] @ w[:, j:j+n] for i in range(0, x.shape[0], m) for j in range(0, w.shape[1], n))

    return capture_tiles(design, MAPPING, directory, Windows(), args, rule, count=len(rows)*len(columns))


def _live_window(a, w, m, n, *, complete=False, reuse=False):
    """Check the actual packed rows and columns, ignoring the sign bit of zero."""
    rows = window_indices(len(a), m, complete=complete, reuse=reuse)
    cols = window_indices(len(w), n, complete=complete)
    left = (a[rows.start*m:rows.stop*m] & 0x7f).any(dim=0)
    right = (w[cols.start*n:cols.stop*n] & 0x7f).any(dim=0)
    return bool((left & right).any())


def _capture(design, directory, name, pairs, quantizer, quantize, product, *, complete=False, reuse=False):
    """Bind the observed PyTorch operands once per SSA edge. Keep raw BF16 partials live across K."""
    import torch
    from m2m.api import convert
    from m2m.contract_tile import tile

    recipe = reference_recipe(design, MAPPING)
    identity = design.name, MAPPING, design.sha256, recipe["contract_sha256"]
    m, n, k = design.software["mappings"][MAPPING]["tile"]
    arguments, chains, expected, windows = [], [], [], []
    panels = {}

    def bind(key, observed, golden):
        np.testing.assert_array_equal(observed, golden.numpy(), strict=True)
        if key not in panels:
            start = len(arguments)
            packed = torch.from_numpy(observed).view(torch.float8_e4m3fn)
            arguments.extend(x.contiguous() for x in packed.split(k, 1))
            panels[key] = range(start, len(arguments))
        return panels[key]

    def padded(value, i, step):
        panel = value[i*step:(i+1)*step]
        return torch.nn.functional.pad(panel, (0, -panel.shape[1] % k, 0, step-len(panel)))

    left = pairs[0][0]
    a, sa = quantize(torch.from_numpy(left.copy()))
    row_ids = window_indices(left.shape[0], m, complete=complete, reuse=reuse)
    restored = np.empty((left.shape[0], pairs[0][1].shape[1]), np.float32) if complete else None
    for index, (lhs, rhs) in enumerate(pairs):
        if not np.array_equal(left, lhs):
            raise ValueError("the source does not have identical shared activations")
        col_ids = window_indices(rhs.shape[1], n, complete=complete)
        tiles, outputs = _windows(design, directory / "pytorch" / str(index), quantizer, lhs, rhs, row_ids, col_ids)
        depth = (lhs.shape[1] + k - 1) // k
        if len(tiles) != depth * len(row_ids) * len(col_ids) or len(outputs) != len(row_ids) * len(col_ids):
            raise ValueError("authored product changed the logical tile grid")
        w, sw = quantize(torch.from_numpy(rhs.T.copy()))
        if not _live_window(a, w, m, n, complete=complete, reuse=reuse):
            raise ValueError(f"{name}: sampled FP8 inputs have no common nonzero reduction lane")
        exponents = [int(sa), int(sw)]
        for p, (i, j) in enumerate(itertools.product(row_ids, col_ids)):
            observed = tiles[p*depth:(p+1)*depth]
            activation, weight = padded(a, i, m), padded(w, j, n)
            a_ids = bind(("lhs", i), np.concatenate([x for x, _, _ in observed], 1), activation)
            w_ids = bind((index, j), np.concatenate([y for _, y, _ in observed], 1), weight)
            chains.append(list(zip(a_ids, w_ids, strict=True)))
            words = product(activation, weight, vec_len=k, variant="numba", compile=False).to(torch.uint16)
            np.testing.assert_array_equal(observed[-1][2], words.numpy(), strict=True)
            raw = words.view(torch.bfloat16)
            expected.append(raw)
            restored_window = _restore(raw, exponents)
            if outputs[p].astype(np.float32).tobytes() != restored_window.tobytes():
                raise ValueError("authored scale restoration differs from the independent BF16 reference")
            rows = [i*m, min((i+1)*m, lhs.shape[0])]
            cols = [j*n, min((j+1)*n, rhs.shape[1])]
            if complete:
                restored[slice(*rows), slice(*cols)] = restored_window[:rows[1]-rows[0], :cols[1]-cols[0]]
            windows.append({"rows": rows, "columns": cols, "logical_k": lhs.shape[1],
                            "padded_k": activation.shape[1], "exponents": exponents})

    class Products(torch.nn.Module):
        def forward(self, *args):
            outputs = []
            for chain in chains:
                partial = None
                for a, w in chain:
                    partial = tile(args[a], args[w], *identity, partial)
                outputs.append(partial)
            return tuple(outputs)

    args = tuple(arguments)
    exported = torch.export.export(Products(), args)
    converted = convert(exported, args)
    converted.module.verify()
    if converted.opaque_calls:
        raise ValueError("timing capture contains opaque calls")
    for actual, golden in zip(exported.module()(*args), expected, strict=True):
        if not torch.equal(actual.view(torch.uint16), golden.view(torch.uint16)):
            raise ValueError(f"{name} differs from the independent raw BF16 reference")
    bundle = directory / "bundle"
    write_capture(bundle, name, converted, tuple(expected), recipe=recipe, export=exported)
    placement = {"schema": "merlin.plan", "placement": {"automatic": {}}}
    source, = lower(bundle, [design], placement, tile_recipe=recipe)
    search = source.dispatch_search
    edges = [e["id"] for e in search["tile_reuse_candidates"] if e["kind"] == "retain_rounded_partial"]
    if len(edges) != sum(len(chain) - 1 for chain in chains):
        raise ValueError("missing a legal rounded continuation")
    # A fixed residency request, never a claim of measured optimality.
    selected = selected_plan(placement, [search])
    if edges:
        selected["placement"]["automatic"]["tile_reuse"][search["program_key"]] = edges
        source, = lower(bundle, [design], selected, tile_recipe=recipe)
    write([source], directory / "placed", selected)
    return {"program": name, "windows": windows, "tiles": search["bound_tile_count"], "retained": len(edges)}, restored


def _shapes(design, geometry):
    """Three scored access patterns, storage limits and one rounded handoff."""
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
    }
    # Reserve distinct padded programs, including more live outputs than accumulators.
    heldout = {
        "grid_tail": (m + 1, (channels + 1) * k - 1, (acc + 1) * n - 1),
        "odd_rows": ((acc + 1) * m, (2 * channels + 1) * k, n),
    }
    cases = synthetic_cases(geometry, {**shapes, **heldout})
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
    write_pretty_json(destination / "study.json", panel)
    write_pretty_json(destination / "timing.json", {
        "schema": "merlin.tile_timing.v1", "source_checks": checks, "programs": programs,
        "encoding_sha256": ENCODING, "dot_sha256": DOT, "timing_scope": "device",
        "study_panel_sha256": sha256_file(destination / "study.json"),
    })
    cases = []
    for row in programs:
        name = row["program"]
        root = destination / name
        placed = root / "placed"
        options = {"plan": placed / "selected-plan.json"}
        if row.get("score_group"):
            options["score_group"] = row["score_group"]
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


def emit_synthetic(design, facts, destination, seed, quantizer, *, panel="development"):
    """Generate a fixed panel from the machine. No application shapes or tensors are inputs."""
    geometry = timing_geometry(design, facts, MAPPING, commands=ATLAS / "cca.json")
    if panel == "sweep":
        cases = _sweep(geometry)
    else:
        development, unseen = _shapes(design, geometry)
        cases = unseen if panel == "heldout" else development
    quantize, product = _references()
    destination.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(seed)
    programs = []
    # Rank full tiles ahead of their padded controls. Each physical grid gets one timing vote.
    scored = {}
    for name, row in sorted(cases.items(), key=lambda item: np.prod(item[1]["shape_mkn"]), reverse=True):
        scored.setdefault(row["grid_mkn"], name)
    for name, row in cases.items():
        pair = _operands(row["shape_mkn"], geometry["tile_mkn"][1], rng)
        record, _ = _capture(design, destination / name, name, [pair], quantizer, quantize, product, complete=True)
        if record["tiles"] != row["cost"]:
            raise ValueError("placed tile count differs from the synthetic grid")
        if name in scored.values() and name not in ("dma_wrap", "bank_capacity", "partial"):
            record["score_group"] = name
        programs.append(record)
    panel = {**geometry, "source": "synthetic", "seed": seed, "performance_candidates": cases, "kind": panel}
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
                       {"plan": root / "reload/selected-plan.json"}))
    return probes


def emit_workload(design, facts, bundle, destination, quantizer, *, prefix=""):
    """Select application windows for evaluation after compiler selection."""
    import torch

    panel, capture, prepared = plan(design, facts, bundle, MAPPING, commands=ATLAS / "cca.json")
    quantize, product = _references()
    if panel["performance_cover"]["uncovered"]:
        raise ValueError(f"incomplete performance cover: {panel['performance_cover']['uncovered']}")
    selected = panel["performance_cover"]["selected"]
    m, _, n = panel["tile_mkn"]

    def live(lhs, rhs, **window):
        a, _ = quantize(torch.from_numpy(lhs))
        w, _ = quantize(torch.from_numpy(rhs.T))
        return _live_window(a, w, m, n, **window)

    operands, bridges, checks = live_products(panel, capture, prepared, live=live)
    panel["pytorch_sources"] = {p.name: p.file_sha256("source.pt2") for p in capture.programs}
    destination.mkdir(parents=True, exist_ok=False)
    programs = []
    for i, key in enumerate(selected):
        name = f"{prefix}perf_{i}"
        row = panel["performance_candidates"][key]
        pairs = [operands[row["program"], op] for op in row["source_operations"]]
        if key in bridges:
            # Materialize one complete head. Preserve the original mask, scaling and softmax.
            names = [f"{name}_left", f"{name}_right"]
            first, scores = _capture(design, destination / names[0], names[0], pairs[:1],
                                     quantizer, quantize, product, complete=True)
            activation = bridges[key](scores)
            second, _ = _capture(design, destination / names[1], names[1], [(activation, pairs[1][1])],
                                 quantizer, quantize, product, complete=True)
            rows = [first, second]
        else:
            probe, _ = _capture(design, destination / name, name, pairs, quantizer, quantize, product,
                                reuse=row["reuse_rows"])
            rows = [probe]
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
    args = parser.parse_args()
    configure_replay([args.bundle])
    quantizer = runpy.run_path(str(args.oot / "frontend/torchao_quantizer.py"))["quantizer"]
    cases = emit_workload(load_design(ATLAS / "spec"), args.facts, args.bundle, args.out, quantizer)
    print(f"{len(cases)} checked device programs in {args.out}")
