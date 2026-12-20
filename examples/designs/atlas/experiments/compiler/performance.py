"""Capture hardware-sized timing probes or evaluate a separate FP32 application."""

import argparse
import os
import runpy
from pathlib import Path

import numpy as np

from merlin.common.digest import sha256_file, write_pretty_json
from merlin.compiler.interface.tiles import reference_recipe
from merlin.compiler.pipeline import lower, selected_plan, write
from merlin.contracts import load_design
from merlin.testgen.quantization.floating import tile_shape, write_capture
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


def _tile(lhs, rhs, seed=None):
    """The eager FX operator. The separate TorchAO reference checks the complete K reduction."""
    import torch

    from merlin.contracts.numerics.anchored import anchored_tile

    raw = [x.contiguous().view(torch.uint8).numpy().tobytes() for x in (lhs, rhs, seed) if x is not None]
    m, k = lhs.shape
    n = rhs.shape[0]
    words = anchored_tile(*raw, m=m, n=n, k=k)
    return torch.frombuffer(bytearray(words), dtype=torch.bfloat16).reshape(m, n)


def _restore(raw, exponents):
    import torch

    value = raw.float().mul(2. ** sum(exponents)).bfloat16()
    nonzero = raw != 0
    if not value.isfinite().all() or (value[nonzero].abs() < torch.finfo(torch.bfloat16).tiny).any():
        raise ValueError("scale restoration exceeds the finite normal BF16 domain")
    return value.float().numpy()


def _capture(design, directory, name, pairs, quantize, product, *, complete=False, reuse=False):
    """Keep the full reduction in one SSA program with live partials and explicit shared operands."""
    import torch
    from m2m.api import convert
    from m2m.contract_tile import register_implementation, tile

    recipe = reference_recipe(design, MAPPING)
    identity = design.name, MAPPING, design.sha256, recipe["contract_sha256"]
    register_implementation(*identity, _tile, fake=tile_shape)
    m, n, k = design.software["mappings"][MAPPING]["tile"]
    scale = design.reduction_policy(MAPPING)["scale"]
    arguments, chains, expected, windows = [], [], [], []
    panels = {}

    def bind(key, x, i, step):
        key = key, i
        if key not in panels:
            window = x[i*step:(i+1)*step]
            padded = torch.nn.functional.pad(window, (0, -x.shape[1] % k, 0, step-window.shape[0]))
            start = len(arguments)
            arguments.extend(t.contiguous().view(torch.float8_e4m3fn) for t in padded.split(k, 1))
            panels[key] = range(start, len(arguments)), padded
        return panels[key]

    # Calibrate each source tensor once, before selecting a window. Reuse only a proven SSA edge.
    left = pairs[0][0]
    a, sa = quantize(torch.from_numpy(left.copy()))
    row_ids = window_indices(left.shape[0], m, complete=complete, reuse=reuse)
    restored = np.empty((left.shape[0], pairs[0][1].shape[1]), np.float32) if complete else None
    for index, (lhs, rhs) in enumerate(pairs):
        if not np.array_equal(left, lhs):
            raise ValueError("the source does not have identical shared activations")
        w, sw = quantize(torch.from_numpy(rhs.T.copy()))
        exponents = [int(sa), int(sw)]
        if (any(not scale["exponent"][0] <= e <= scale["exponent"][1] for e in exponents)
                or not scale["sum"][0] <= sum(exponents) <= scale["sum"][1]):
            raise ValueError("activation or weight scale outside the numerical contract")
        col_ids = window_indices(rhs.shape[1], n, complete=complete)
        for i in row_ids:
            a_ids, activation = bind("lhs", a, i, m)
            for j in col_ids:
                w_ids, weight = bind(index, w, j, n)
                chains.append(list(zip(a_ids, w_ids, strict=True)))
                words = product(activation, weight, vec_len=k, variant="numba", compile=False)
                raw = words.to(torch.uint16).view(torch.bfloat16)
                expected.append(raw)
                restored_window = _restore(raw, exponents)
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
    write_capture(bundle, name, converted, tuple(expected), recipe=recipe)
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
    """One dependency chain, two complementary reuse patterns and two unscored storage checks."""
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


def emit_synthetic(design, facts, destination, seed, *, heldout=False):
    """Generate a fixed panel from the machine. No application shapes or tensors are inputs."""
    geometry = timing_geometry(design, facts, MAPPING, commands=ATLAS / "cca.json")
    development, unseen = _shapes(design, geometry)
    cases = unseen if heldout else development
    quantize, product = _references()
    destination.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(seed)
    programs = []
    for name, row in cases.items():
        pair = _operands(row["shape_mkn"], geometry["tile_mkn"][1], rng)
        record, _ = _capture(design, destination / name, name, [pair], quantize, product, complete=True)
        if record["tiles"] != row["cost"]:
            raise ValueError("placed tile count differs from the synthetic grid")
        if name not in ("dma_wrap", "bank_capacity"):
            record["score_group"] = name
        programs.append(record)
    panel = {**geometry, "source": "synthetic", "seed": seed, "performance_candidates": cases}
    return _write_study(destination, panel, programs, {})


def emit_workload(design, facts, bundle, destination):
    """Select application windows for evaluation after compiler selection."""
    panel, capture, prepared = plan(design, facts, bundle, MAPPING, commands=ATLAS / "cca.json")
    quantize, product = _references()
    selected = panel["performance_cover"]["selected"]
    operands, bridges, checks = live_products(panel, capture, prepared)
    destination.mkdir(parents=True, exist_ok=False)
    programs = []
    for i, key in enumerate(selected):
        name = f"perf_{i}"
        row = panel["performance_candidates"][key]
        pairs = [operands[row["program"], op] for op in row["source_operations"]]
        if row["batched"]:
            pairs = [(a[0], w[0]) for a, w in pairs]
        if key in bridges:
            # Materialize one complete head. Preserve the original mask, scaling and softmax.
            names = [f"{name}_left", f"{name}_right"]
            first, scores = _capture(design, destination / names[0], names[0], pairs[:1],
                                     quantize, product, complete=True)
            activation = bridges[key](scores)
            second, _ = _capture(design, destination / names[1], names[1], [(activation, pairs[1][1])],
                                 quantize, product, complete=True)
            rows = [first, second]
        else:
            probe, _ = _capture(design, destination / name, name, pairs, quantize, product,
                                reuse=row["reuse_rows"])
            rows = [probe]
        if sum(case["tiles"] for case in rows) != row["cost"]:
            raise ValueError("placed tile count differs from the selected workload window")
        programs.extend({**case, "score_group": key} for case in rows)
    return _write_study(destination, panel, programs, checks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--facts", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cases = emit_workload(load_design(ATLAS / "spec"), args.facts, args.bundle, args.out)
    print(f"{len(cases)} checked device programs in {args.out}")
