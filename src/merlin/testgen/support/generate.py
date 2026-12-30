"""Derive executable PyTorch obligations for supported design semantics and search the ATen registry."""

from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
from functools import partial
from pathlib import Path

import numpy as np
from xdsl.utils.exceptions import VerifyException

from merlin.common.digest import sha256_file
from merlin.compiler.discovery.space import analyze_dispatch
from merlin.contracts.numerics.arithmetic import bounded_signed_dot, signed_bounds
from merlin.contracts.numerics.readout import (
    SCALED,
    equivalent_round_clamp_orders,
    evaluate,
)
from merlin.verification import reference
from merlin.verification.design_reference import matmul


def _write(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def _inputs(shape, batched, form):
    m, k, n = shape
    rng = np.random.default_rng(42)
    prefix = (2,) if batched else ()

    def draw(rows, cols):
        return rng.integers(-9, 10, size=(*prefix, rows, cols), dtype=np.int8)

    lhs, rhs = draw(m, k), draw(k, n)
    # Guarantee half ties of both signs and saturated outputs on the tail witness.
    lhs[..., :2, :] = 0
    lhs[..., 0, 0] = 1
    if m > 1:
        lhs[..., 1, 0] = 4
    values = [1, 3, -1, -3, 100, -100]
    rhs[..., 0, : min(n, len(values))] = values[:n]
    if form == "independent":
        return [lhs, rhs, draw(m, k), draw(k, n)]
    if form == "shared_rhs":
        return [lhs, rhs, draw(m, k)]
    if form == "shared_lhs":
        return [lhs, rhs, draw(k, n)]
    if form == "bias":
        return [lhs, rhs, np.arange(n, dtype=np.int32)]
    return [lhs, rhs]


def _expected(design, mapping, exit_name, form, args):
    def dot(a, b):
        if a.ndim == 3:
            return np.stack([dot(x, y) for x, y in zip(a, b, strict=True)])
        return np.asarray(
            matmul(design, mapping, a.tolist(), b.tolist()), dtype=np.int32
        )

    lhs, rhs, *extra = args
    raw = dot(lhs, rhs)
    if form == "raw":
        return [raw]
    if form == "bias":
        return [raw + extra[0]]
    if form == "independent":
        return [raw, dot(*extra)]
    if form == "shared_rhs":
        return [raw, dot(extra[0], rhs)]
    if form == "shared_lhs":
        return [raw, dot(lhs, extra[0])]
    if form == "floor":
        return [np.floor(raw.astype(np.float32) * 0.5).clip(-128, 127).astype(np.int8)]
    acc = np.maximum(raw, 0) if form == "relu_scaled" else raw
    narrow = [evaluate(design, exit_name, int(x), scale=0.5) for x in acc.flat]
    result = np.array(narrow, dtype=np.int8).reshape(acc.shape)
    return [raw, result] if form == "live_raw" else [result]


def _exact(actual, expected):
    return len(actual) == len(expected) and all(
        a.dtype == b.dtype and np.array_equal(a, b)
        for a, b in zip(actual, expected, strict=True)
    )


def _probe(root, design, mapping, op, widened, shape, batched, form, exit_name, index):
    import torch

    from merlin.testgen.support.registry import Witness

    row = {
        "overload": str(op),
        "widened": widened,
        "shape_mkn": shape,
        "batched": batched,
        "form": form,
        "mapping": mapping,
        "exit": exit_name,
        "device_execution": "unverified",
    }
    arrays = _inputs(shape, batched, form)
    args = tuple(torch.from_numpy(a.copy()) for a in arrays)
    output_format = design.numerics["readouts"][exit_name]["output"]
    output_bits = design.numerics["formats"][output_format]["bits"]
    model = Witness(op, widened, form, signed_bounds(output_bits))
    return capture_operator(root, design, row, model, args, arrays, index,
                    expected=lambda: _expected(design, mapping, exit_name, form, arrays))


def capture_operator(root, design, row, model, args, arrays, index, *, expected=None, float_policy=None, backend=None):
    import torch
    from m2m.api import convert

    from merlin.verification.numerical import compare

    def agrees(actual, wanted):
        if row.get("source") in {"mixed_product", "mixed_window"}:
            return _exact(actual, wanted) and all(
                a.tobytes() == b.tobytes() for a, b in zip(actual, wanted, strict=True)
            )
        if float_policy is None:
            return _exact(actual, wanted)
        return len(actual) == len(wanted) and all(compare(a, b, float_policy)["ok"]
                                                  for a, b in zip(actual, wanted, strict=True))

    mapping = row["mapping"]
    stage = "eager"
    try:
        with torch.no_grad():
            result = model(*args)
        outputs = result if isinstance(result, tuple) else (result,)
        eager = [v.detach().numpy() for v in outputs]
        wanted = expected() if expected is not None else eager
        if expected is not None:
            if not agrees(eager, wanted):
                return dict(row, status="different_numerics")
            row["eager_exact"] = _exact(eager, wanted)
        row["golden_source"] = "design_reference" if expected is not None else "pytorch_eager"
        stage = "export"
        exported = torch.export.export(model, args)
        if expected is None or "window" in row or row.get("source") in {"indexed", "mixed_product", "mixed_window"}:
            with torch.no_grad():
                replayed = exported.module()(*args)
            replayed = replayed if isinstance(replayed, tuple) else (replayed,)
            values = [v.detach().numpy() for v in replayed]
            if not agrees(values, wanted):
                return dict(row, status="export_numerical_mismatch")
            row["export_exact"] = _exact(values, wanted)
        converted = convert(exported, args)
        converted.module.verify()
        row["sites"] = converted.original_aten_sites
        if "window" in row or "patches" in row:
            # Dispatch sites name model2MLIR regions, not the Python or FX operation.
            sources = {s["site"] for s in row["sites"] if s["overload"] == row["overload"]}
            row["source_regions"] = sorted({
                region.data for inst in converted.module.walk()
                if (region := inst.attributes.get("prov.region_id")) is not None
                and any(site.data in sources for site in inst.attributes.get("prov.original_sites", ()))
            })
        if converted.opaque_calls:
            return dict(row, status="opaque", opaque=converted.opaque_calls)
        stage = "mlir_execution"
        observed = reference.evaluate(converted.module, arrays)
        if not agrees(observed, wanted):
            return dict(row, status="mlir_numerical_mismatch")
        row["mlir_exact"] = _exact(observed, wanted)
        if float_policy is not None:
            row["mlir_comparison"] = [compare(a, b, float_policy) for a, b in zip(observed, wanted, strict=True)]
        stage = "discovery"
        space = analyze_dispatch(design, converted.mlir_text, converted.original_aten_sites)
        report = space["candidates"]
        interface = None
        refusal = None
        if row.get("source") == "operator_family":
            from merlin.compiler.frontend import FrontendRefusal

            stage = "interface"
            try:
                interface = _family_interface(root, design, converted, wanted, index, row, backend)
            except FrontendRefusal as error:
                refusal = str(error)
            if interface is not None:
                from merlin.oot.repository.forms import forms_of

                row["dispatches"] = forms_of(interface.text)
                if backend:
                    backend.check(row["dispatches"])
                actual = reference.evaluate(reference.parse(interface.text), arrays)
                if not agrees(actual, wanted):
                    return dict(row, status="interface_numerical_mismatch")
                row["interface_exact"] = _exact(actual, wanted)
                if float_policy is not None:
                    row["interface_comparison"] = [compare(a, b, float_policy) for a, b in zip(actual, wanted, strict=True)]
    except (
        ValueError,
        RuntimeError,
        TypeError,
        IndexError,
        VerifyException,
        NotImplementedError,
    ) as error:
        return dict(row, status=stage + "_refused", reason=str(error)[:600])

    folder = root / "tests" / f"case-{index:03d}"
    folder.mkdir(parents=True)
    torch.export.save(exported, folder / "program.pt2")
    from merlin.testgen.workload.aten_source import write_declaration

    write_declaration(exported, folder / "program.py")
    (folder / "program.mlir").write_text(converted.mlir_text)
    _write(folder / "candidates.json", report)
    _write(folder / "placement.json", space)
    if row.get("source") in {"operator_family", "indexed"}:
        from .matching import analyze

        math = analyze(exported, design, include_graph=True)
        if graph := math.pop("egraph_mlir", None):
            (folder / "egraph.mlir").write_text(graph)
            row["egraph"] = "egraph.mlir"
        _write(folder / "math.json", math)
        if row["source"] == "indexed":
            def matched(result):
                if not result or not result["complete"]:
                    return False
                if "consumer" in row:
                    return any(p["mappings"] == [mapping, row["consumer"]] for p in result["fusion_candidates"])
                return any(m["mapping"] == mapping for m in result["matches"])

            row["export_match"] = matched(math)
            row["mlir_match"] = matched(report.get("indexed_candidates"))
        row["math"] = "math.json"
    if interface is not None:
        (folder / "interface.mlir").write_text(interface.text)
        row["interface"] = interface.record["interface"]
    np.savez(
        folder / "tensors.npz",
        **{f"arg{i}": v for i, v in enumerate(arrays)},
        **{f"out{i}": v for i, v in enumerate(wanted)},
    )
    row.update(
        directory=str(folder.relative_to(root)),
        status="checked",
        arguments=len(args),
        outputs=len(wanted),
        mlir_sha256=hashlib.sha256(converted.mlir_text.encode()).hexdigest(),
        artifacts={path.name: sha256_file(path) for path in sorted(folder.iterdir()) if path.is_file()},
        groups=[{"parameters": g["parameters"], "sites": g["original_sites"], "exit": g["exit"]}
                for g in report.get("grouped_products", ()) if g["mapping"] == mapping],
        regions=[
            {
                "exit": r["exit"],
                "parameters": r["parameters"],
                "sites": r["original_sites"],
            }
            for r in report["regions"]
            if r["mapping"] == mapping
        ],
    )
    if row.get("source") == "indexed" and not (row["export_match"] and row["mlir_match"]):
        row.update(status="indexed_match_unproved")
    if refusal is not None:
        row.update(status="frontend_refused", reason=refusal)
    return row


def _family_interface(root, design, converted, wanted, index, row, backend):
    from m2m.bundle import write_manifest, write_program
    from m2m.inspect import census

    from merlin.compiler.frontend.bundle import open_bundle
    from merlin.compiler.pipeline import lower

    # Use real bundle admission so a witness accepted here can join the OOT corpus.
    with tempfile.TemporaryDirectory(dir=root.parent) as scratch:
        bundle = Path(scratch)
        entry = write_program(bundle / "forward", mlir_text=converted.mlir_text,
                              arguments=converted.arguments, outputs=wanted)
        write_manifest(bundle, {
            "format": "as_authored", "workload": {"name": f"aten_case_{index:03d}"},
            "programs": [{"name": "forward", "dir": "forward", "census": census(converted.module), **entry}],
        })
        options = backend.options(row) if backend else {}
        result, = lower(open_bundle(bundle), [design], check_level="none",
                        outlined=backend is None or backend.compiler.outlined_dispatches, **options)
    return result


def _windows(root, design, mapping, raw, inventory, rows, backend):
    """Retain missing proofs and host placements alongside admitted window products."""
    import torch

    from .registry import window_calls
    from .signed_planes import sample_window

    probes = {}
    for op, window, call in window_calls(inventory):
        derivation = window.derive(design, mapping)
        shapes = [window.image, window.weights]
        if call.bias:
            shapes.append((window.weights[0],))
        row = {
            "overload": op, "form": "raw", "mapping": mapping, "exit": raw, "source": "operator_family",
            "widened": True, "batched": False, "input_shapes": shapes, "device_execution": "unverified",
            "window": derivation,
        }
        probes[op] = len(rows)
        if not derivation["signed_dot"] or raw is None:
            reason = "unproved_bounded_signed_dot" if not derivation["signed_dot"] else "no_raw_readout_binding"
            try:
                arrays, expected, row["signed_planes"] = sample_window(design, mapping, window, call.bias)
            except ValueError as error:
                rows.append(dict(row, status="unproved", reason=reason, decomposition_refusal=str(error)))
                continue
            row["direct_refusal"] = reason
            args = tuple(torch.from_numpy(a.copy()) for a in arrays)
            case = capture_operator(root, design, row, call, args, arrays, len(rows), backend=backend,
                                    expected=lambda expected=expected: expected)
            rows.append(case)
            continue
        rng = np.random.default_rng(42)
        arrays = [rng.integers(-3, 4, size=shape, dtype=np.int8) for shape in shapes]
        args = tuple(torch.from_numpy(a.copy()) for a in arrays)
        case = capture_operator(root, design, row, call, args, arrays, len(rows), backend=backend,
                                expected=partial(window.evaluate, design, mapping, *arrays))
        sites = set(case.get("source_regions", ()))
        case["window_dispatches"] = [
            d for d in case.get("dispatches", ())
            if case.get("interface_exact") and case["status"] == "checked"
            and d.get("mapping") == mapping and d["unit"] == design.name and sites.intersection(d["sites"])
        ]
        rows.append(case)
    return probes


def _operator_families(root, design, mapping, exit_name, tile, inventory, rows, backend):
    """Probe functional contraction signatures outside the two-matrix screen."""
    import torch

    from merlin.testgen.support.registry import contraction_calls

    rng = np.random.default_rng(42)
    probes = {}
    for op, (shapes, call) in contraction_calls(inventory, tile).items():
        arrays = tuple(rng.integers(-3, 4, size=shape, dtype=np.int8) for shape in shapes)
        args = tuple(torch.from_numpy(a.copy()) for a in arrays)
        row = {
            "overload": op, "form": "raw", "mapping": mapping, "exit": exit_name,
            "source": "operator_family", "widened": True,
            "batched": op in {"aten.baddbmm.default", "aten.addbmm.default"},
            "input_shapes": [list(a.shape) for a in arrays], "device_execution": "unverified",
        }
        probes[op] = len(rows)
        rows.append(capture_operator(root, design, row, call, args, arrays, len(rows), backend=backend))
    return probes


def _obligations(design, mapping, raw, bindings):
    """Each condition has an independent expected region predicate, independent of its observed candidates."""
    obligations = [
        ("raw", raw, True, "tile"),
        ("raw", raw, True, "tail"),
        ("raw", raw, True, "m_tail"),
        ("raw", raw, True, "k_tail"),
        ("raw", raw, True, "n_tail"),
        ("raw", raw, True, "batched_tail"),
        ("independent", raw, True, "tail"),
    ]
    if any("bias_preload" in b for b in bindings.values()):
        obligations.append(("bias", raw, True, "tail"))
    for name, binding in bindings.items():
        if design.numerics["readouts"][name]["steps"] == SCALED:
            obligations.extend(
                (form, name, expected, "tail")
                for form, expected in [
                    ("scaled", True),
                    ("floor", False),
                    ("live_raw", False),
                ]
            )
            bits = design.numerics["formats"][design.numerics["readouts"][name]["output"]]["bits"]
            if bits == 8:
                for order in equivalent_round_clamp_orders(*signed_bounds(bits)):
                    obligations.append(("readout." + ".".join(order), name, True, "tail"))
            if "relu_after_narrow" in binding:
                obligations.append(("relu_scaled", name, True, "tail"))
    retained = design.software["mappings"][mapping].get("retained_inputs", ())
    spec = design.software["mappings"][mapping]
    space = spec["result_storage"]
    memory = design.memory(space)
    m, n, _ = spec["tile"]
    extra = m * n * memory["row_bytes"] // memory["row_elements"]
    can_retain = design.tile_storage(mapping)["bytes"][space] + extra <= memory["bytes"]
    for side in ("lhs", "rhs"):
        obligations.append(
            ("shared_" + side, raw, side in retained and can_retain, "tail")
        )
    return obligations


def _region_matches(row, form, exit_name):
    sites = {
        s["site"] for s in row.get("sites", []) if s["overload"] == row["overload"]
    }
    if form == "independent":
        return any(g["exit"] == exit_name and g["parameters"].get("batch_products") == 2
                   and len(sites.intersection(g["sites"])) == 2 for g in row.get("groups", ()))
    for r in row.get("regions", []):
        if not sites.intersection(r["sites"]):
            continue
        if r["exit"] != exit_name:
            continue
        params = r["parameters"]
        if form == "bias" and "bias_argument" not in params:
            continue
        if form == "relu_scaled" and not params.get("relu"):
            continue
        if form.startswith("shared_") and params.get("retain") != form.split("_")[1]:
            continue
        return True
    return False


def _mixed_product(root, design, outcome, seed, index, form, lanes):
    """Compare a real source operator against the same tile used by the packed oracle."""
    import torch

    from merlin.contracts.dialects.virtual import (
        evaluate_virtual_tile,
        virtual_tile_signatures,
    )
    from merlin.contracts.numerics.identity import product_contract

    from .mixed import product_sample

    class RoundOnce(torch.nn.Module):
        def forward(self, *args):
            result = torch.mm(*args) if len(args) == 2 else torch.addmm(*args)
            return result, result.to(torch.bfloat16).float()

    name = outcome["mapping"]
    sig = virtual_tile_signatures(design)[name]
    row = {
        "mapping": name, "source": "mixed_product", "form": form,
        "overload": "aten.addmm.default" if sig.seeded else "aten.mm.default",
        "semantics_sha256": outcome["semantics_sha256"], "device_executed": False,
    }
    try:
        sample = product_sample(design, sig, product_contract(design, name, sig), seed, form=form)
        source = sample.source()
        if sample.expected.tobytes() != evaluate_virtual_tile(design, name, *sample.packed):
            return dict(row, status="virtual_tile_mismatch")
    except ValueError as error:
        return dict(row, status="source_refused", reason=str(error))
    row["source_dtype"] = str(source.accumulator.dtype)
    args = tuple(map(torch.from_numpy, source.inputs))
    case = capture_operator(root, design, row, RoundOnce(), args, source.inputs, index,
                            expected=lambda: (source.accumulator, source.rounded))
    if case["status"] == "checked":
        folder = root / case["directory"]
        for i, data in enumerate(sample.packed):
            path = folder / f"operand-{i}.bin"
            path.write_bytes(data)
            case["artifacts"][path.name] = sha256_file(path)
        case["tile_comparison"] = source.comparison
        if sig.seeded:
            from merlin.testgen.qualification.application import register_program
            from merlin.verification.command_stream import Abstained, Refuted

            from .lanes import register_handoffs

            lhs, rhs, initial = sample.packed
            try:
                case["register_probe"] = register_program(
                    design, name, [(lhs, rhs)], sample.expected.tobytes(), folder, initial=initial,
                )
            except (ValueError, Abstained, Refuted) as error:
                case["probe_refusal"] = str(error)
            else:
                case["register_handoffs"] = register_handoffs(design, name, sample, folder, lanes)
    return case


def _mixed_window(root, design, rows, product_index):
    """Exercise the same packed tile through a different source layout and operator."""
    import torch

    from .mixed import SourceProduct

    class Window(torch.nn.Module):
        def __init__(self, stride):
            super().__init__()
            self.stride = tuple(stride)

        def forward(self, image, filters, *residual):
            result = torch.nn.functional.conv2d(image, filters, stride=self.stride)
            if residual:
                result = result + residual[0]
            return result, result.to(torch.bfloat16).float()

    product = rows[product_index]
    with np.load(root / product["directory"] / "tensors.npz", allow_pickle=False) as tensors:
        inputs = tuple(tensors[f"arg{i}"] for i in range(product["arguments"]))
        tile = SourceProduct(inputs, tensors["out0"], tensors["out1"], product["tile_comparison"])
    window, layout = tile.windows()
    row = {"source": "mixed_window", "mapping": product["mapping"], "form": "nonoverlapping",
           "product_case": product_index, "patches": layout, "semantics_sha256": product["semantics_sha256"],
           "overload": "aten.conv2d.default", "device_executed": False, "tile_comparison": window.comparison}
    args = tuple(map(torch.from_numpy, window.inputs))
    return capture_operator(root, design, row, Window(layout["stride"]), args, window.inputs, len(rows),
                            expected=lambda: (window.accumulator, window.rounded))


def _mapping(root, design, name, inventory, operators, rows, backend):
    spec = design.software["mappings"][name]
    bindings = design.software.get("readout_bindings", {}).get(name, {})
    paths = design.numerics.get("readouts", {})
    raw_exits = [key for key in bindings if not paths[key]["steps"]]
    result = {
        "mapping": name,
        "screens": [],
        "obligations": [],
        "unbound_readouts": sorted(set(paths) - set(bindings)),
        "unmodeled_bound_readouts": [
            key for key in bindings if paths[key]["steps"] not in ([], SCALED)
        ],
    }
    def finish(status):
        cases = result.setdefault("operator_family_cases", {})
        cases.update(_windows(root, design, name, next(iter(raw_exits), None), inventory, rows, backend))
        return dict(result, status=status)

    if not raw_exits or not bounded_signed_dot(design, name, spec["tile"][2]):
        return finish("no_generator_for_mapping")
    raw = raw_exits[0]
    from merlin.testgen.support.registry import screen

    m, n, k = spec["tile"]
    tile = (m, k, n)
    tail = (m + 1, k + 2, n + 3)
    geometries = {"tile": tile, "tail": tail, "batched_tail": tail,
                  "m_tail": (m + 1, k, n), "k_tail": (m, k + 2, n), "n_tail": (m, k, n + 3)}
    if max(tail) > 128 or not bounded_signed_dot(design, name, tail[1]):
        return finish("outside_probe_bounds")
    winners = {}
    for batched in (False, True):
        for widened in (False, True):
            candidates, outcomes = screen(operators, tail, batched, widened)
            result["screens"].append(
                {
                    "batched": batched,
                    "widened": widened,
                    "outcomes": outcomes,
                    "candidates": [str(op) for op in candidates],
                }
            )
            for op in candidates:
                index = len(rows)
                row = _probe(
                    root, design, name, op, widened, tail, batched, "raw", raw, index
                )
                row["source"] = "registry"
                rows.append(row)
                if _region_matches(row, "raw", raw):
                    winners.setdefault(batched, (op, widened, index))
    obligations = _obligations(design, name, raw, bindings)
    obligations.extend(("raw", key, True, "tail") for key in raw_exits[1:])
    for form, exit_name, expected, geometry in obligations:
        item = {
            "form": form,
            "mapping": name,
            "exit": exit_name,
            "raw_exit": raw,
            "geometry": geometry,
            "expect_match": expected,
            "sources": [
                f"sw.mappings.{name}",
                f"sw.readout_bindings.{name}",
                f"nums.readouts.{exit_name}",
            ],
        }
        result["obligations"].append(item)
        batch = geometry == "batched_tail"
        if batch not in winners:
            item["status"] = "no_matched_source_witness"
            continue
        op, widened, index = winners[batch]
        if form != "raw" or geometry not in ("tail", "batched_tail"):
            index = len(rows)
            rows.append(
                _probe(
                    root,
                    design,
                    name,
                    op,
                    widened,
                    geometries[geometry],
                    batch,
                    form,
                    exit_name,
                    index,
                )
            )
            rows[-1]["source"] = "obligation"
        row = rows[index]
        ok = satisfies(row, item)
        item.update(case=index, status="satisfied" if ok else "unmet")
    result["operator_family_cases"] = _operator_families(root, design, name, raw, tail, inventory, rows, backend)
    return finish("probed")


def satisfies(row, obligation):
    actual = _region_matches(row, obligation["form"], obligation["exit"])
    raw_count = sum(
        r["exit"] == obligation["raw_exit"] and not r["parameters"].get("retain")
        for r in row.get("regions", [])
    )
    required_raw = 2 if obligation["form"].startswith("shared_") or obligation["form"] == "independent" else 1
    return (
        row["status"] == "checked"
        and actual == obligation["expect_match"]
        and raw_count >= required_raw
    )


def _observations(design, bundles, root):
    from m2m.coverage import report as inventory

    from merlin.testgen.support.coverage import coverage

    path = root / "workload-inventory.json"
    _write(path, inventory(bundles))
    results = coverage(design, path, bundles)
    _write(root / "workload-coverage.json", results)
    return {
        "bundles": len(bundles),
        "deployed_sites": len(results["deployed_sites"]),
        "matched_deployed_sites": sum(
            bool(s["regions"]) for s in results["deployed_sites"]
        ),
        "report": "workload-coverage.json",
    }


def _index(report):
    lines = [
        "# Design-derived PyTorch support",
        "",
        (
            f"PyTorch {report['torch']} exposed {report['registry_overloads']} ATen overloads. "
            f"{len(report['binary_functional_schemas'])} schemas met the functional two-input signature."
        ),
        "",
        report["domain"] + ".",
        "",
        (
            "[Registry](registry.json) · [Detailed outcomes and operand signatures](support.json) · "
            "[Generated pytest suite](tests/test_support.py)"
        ),
        "",
        (
            "A matched region carries the call's exported provenance. For binary and window probes the CPU output "
            "and interpreted MLIR must equal the independent design reference. "
            "Other family-specific calls use CPU PyTorch as the golden and also check the lowered interface. "
            "Device execution is unverified. Open a case’s `candidates.json` and inspect the region’s "
            "`derivation` for the scalar equations, reduction bounds, and any scaled readout identity."
        ),
        "",
        ("Run `python -m pytest tests/test_support.py` here to check saved file hashes and exported outputs. "
        "Set `MERLIN_DESIGN_SPEC` to the original spec directory to replay the MLIR, placement interfaces, "
        "indexed equations and matching checks with Merlin installed."),
        "",
    ]
    if "register_chains" in report:
        lines.extend([
            ("[Register handoffs](register_chains.json) compare decoded CPU updates with indexed equations. "
            "A scalable register group needs a selected instance. Run `merlin design system SPEC --qualify` "
            "on a system that selects its register geometry."), "",
        ])
    lines.extend([
        "| Mapping | Overload | Batch | Widen inputs | Sample evidence |",
        "| --- | --- | --- | --- | --- |",
    ])
    for row in report["cases"]:
        if row.get("source") not in {"registry", "operator_family"}:
            continue
        evidence = row["status"]
        if evidence == "checked":
            evidence = (
                "matched region"
                if _region_matches(row, "raw", row["exit"])
                else "exact outputs, no region"
            )
        if "directory" in row:
            evidence = f"[{evidence}]({row['directory']}/)"
        lines.append(
            f"| {row['mapping']} | `{row['overload']}` | {row['batched']} | {row['widened']} | {evidence} |"
        )
    windows = [r for r in report["cases"] if "window" in r]
    if windows:
        lines += ["", "## Window contractions", "",
                  ("Each row concerns one input shape. M, K and N are per group. A schedule describes the "
                  "checked compiler input. Hardware loop use needs emitted command evidence."), "",
                  "| Mapping | Source | M × K × N | Signed dot | Eager exact | Interface | Selected schedule |",
                  "| --- | --- | --- | --- | --- | --- | --- |"]
        for row in windows:
            geometry = " × ".join(map(str, row["window"]["per_group_mkn"]))
            proof = "proved" if row["window"]["signed_dot"] else "unproved"
            if witness := row.get("signed_planes"):
                proof = f"{witness['tiles']} sampled digit tiles, host recombination"
            schedules = [d.get("schedule", "product") for d in row.get("window_dispatches", ())]
            outcome = row["status"] if row["status"] != "unproved" else row["reason"]
            if row.get("interface_exact") and not row["dispatches"]:
                outcome = "host only"
            lines.append(f"| {row['mapping']} | `{row['overload']}` | {geometry} | {proof} | "
                         f"{row.get('eager_exact', '—')} | {outcome} | {', '.join(schedules) or '—'} |")
    for mapping in report["mappings"]:
        lines += [
            "",
            f"## {mapping['mapping']} obligations",
            "",
            f"Mapping status: {mapping['status']}.",
            "",
            "| Geometry | Test | Exit | Expect region | Outcome |",
            "| --- | --- | --- | --- | --- |",
        ]
        for item in mapping["obligations"]:
            outcome = item["status"]
            if "case" in item and (
                folder := report["cases"][item["case"]].get("directory")
            ):
                outcome = f"[{outcome}]({folder}/placement.json)"
            lines.append(
                f"| {item['geometry']} | {item['form']} | {item['exit']} | {item['expect_match']} | {outcome} |"
            )
        lines.extend(
            [
                "",
                "Numerical exits without a hardware binding: "
                + ", ".join(mapping["unbound_readouts"])
                if mapping["unbound_readouts"]
                else "",
            ]
        )
        if mapping["unmodeled_bound_readouts"]:
            lines.append(
                "Bound exits requiring a witness generator: "
                + ", ".join(mapping["unmodeled_bound_readouts"])
            )
    indexed = [r for r in report["cases"] if r.get("source") == "indexed"]
    if indexed:
        lines += ["", "## Indexed equations", "",
                  "Checked cases agree with the CPU equation and match both the export and MLIR.", ""]
        for row in indexed:
            link = f" [Evidence]({row['directory']}/math.json)" if "directory" in row else ""
            lines.append(f"- {row['mapping']} · {row['overload']} · {row['status']}{link}")
    if "fused_equations" in report:
        lines += ["", "## Single-rounding equations", "",
                  "These CPU checks use explicit MLIR or selected runtime rounding states. FX lowering is unverified.", ""]
        for row in report["fused_equations"]:
            lines.append(f"- {row['mapping']} · {row['policy']} · {row['status']}")
    if "mixed_equivalence" in report:
        lines += ["", "## Mixed precision", "",
                  ("[Sampled product comparisons](mixed.json) include independent CPU arithmetic and "
                  "a rounding control. The samples do not qualify device execution."), "",
                  ("The source test rounds the exact product to BF16 once. Differences rule out that "
                  "substitution for these inputs. Agreement on one sample cannot establish legality."), "",
                  ("The disjoint convolution windows reuse the same operands. They test indexing "
                   "and layout and count as the same arithmetic sample."), "",
                  "| Mapping | Form | Source | Different BF16 words | Outcome |",
                  "| --- | --- | --- | --- | --- |"]
        for case in report["cases"]:
            if case.get("source") not in ("mixed_product", "mixed_window"):
                continue
            comparison = case.get("tile_comparison")
            result = comparison["verdict"] if comparison else case["status"]
            count = f"{comparison['mismatches']}/{comparison['words']}" if comparison else "—"
            op = case["overload"]
            if "directory" in case:
                op = f"[{op}]({case['directory']}/program.py)"
            lines.append(f"| {case['mapping']} | {case['form']} | {op} | {count} | {result} |")
    transfers = [(c, h) for c in report["cases"] for h in c.get("register_handoffs", [])]
    if transfers:
        lines += ["", "## Register handoffs", "",
                  ("Each control omits the consumer and retains the physical product. "
                   "Predictions require separate device execution."), ""]
        for case, item in transfers:
            label = f"{case['mapping']} → {item['consumer']} ({case['form']})"
            if "directory" in item:
                label = f"[{label}]({case['directory']}/{item['directory']}/commands.json)"
            lines.append(f"- {label} · {item['status']} · {item['changed_words']} changed words")
    if "lane_equivalence" in report:
        lines += ["", "## BF16 arithmetic", "",
                  ("[Lane evidence](lanes.json) includes exhaustive unary comparisons and sampled pair and row probes. "
                  "Device placement requires separate verification.")]
    if "observations" in report:
        lines += [
            "",
            "[Coverage of supplied workload captures](workload-coverage.json)",
        ]
    native = report.get("fused_equations", []) + report.get("stateful_equations", [])
    if native:
        lines += ["", "## Direct equation probes", "",
                  "These probes bypass FX capture and do not establish device placement.", "",
                  "| Mapping | Instruction | Evidence | Files |", "| --- | --- | --- | --- |"]
        for probe in native:
            files = " · ".join(f"[{name}]({probe['directory']}/{name})" for name in probe.get("artifacts", {}))
            lines.append(f"| {probe['mapping']} | {probe['instruction']} | {probe['status']} | {files} |")
    return "\n".join(lines) + "\n"


def generate_support(design, out, bundles=(), *, repository=None):
    import torch

    from merlin.contracts.numerics.identity import contracts
    from merlin.testgen.qualification.admission import Admission
    from merlin.testgen.support.registry import binary_schemas

    backend = Admission.read(Path(repository), design, None) if repository is not None else None
    out = Path(out)
    if out.exists() or out.is_symlink():
        raise FileExistsError("support discovery needs a fresh output directory")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as scratch:
        root = Path(scratch) / "report"
        (root / "tests").mkdir(parents=True)
        inventory, operators = binary_schemas()
        _write(root / "registry.json", inventory)
        rows = []
        mappings = [
            _mapping(root, design, name, inventory, operators, rows, backend)
            for name in design.software["mappings"]
        ]
        if design.software.get("indexed"):
            from .indexed import generate_indexed

            generate_indexed(root, design, rows)
        report = {
            "schema": "merlin.design_support",
            "numerical_contracts": contracts(design),
            "design_sha256": design.sha256,
            "torch": str(torch.__version__),
            "family_admission": backend.identity if backend else None,
            "registry_overloads": len(inventory),
            "binary_functional_schemas": [str(op) for op in operators],
            "matched_overloads": sorted({row["overload"] for row in rows
                                         if row.get("source") in {"registry", "operator_family"}
                                         and row["status"] == "checked"
                                         and _region_matches(row, "raw", row["exit"])}),
            "domain": "The binary screen uses CPU strided signed i8 inputs, direct or widened to i32. It "
            "uses two tensors and default options, with an i32 matrix or batched result. Family "
            "probes use the shapes and options required by each operator. Indexed probes use declared tensor ports",
            "mappings": mappings,
            "cases": rows,
        }
        from ..qualification.masks import qualify_masks
        from ..qualification.register_chains import qualify_chains
        from ..qualification.registers import qualify_registers
        from ..qualification.vectors import qualify_vectors
        from ..qualification.warp_fences import qualify_fences
        from ..qualification.warp_memory import qualify_accesses
        from ..qualification.warp_visibility import qualify_visibility
        from .fused import generate_fused
        from .lanes import qualify_lanes
        from .mixed import qualify_mixed
        from .writeback import generate_updates

        if masks := qualify_masks(design):
            _write(root / "warp_control.json", masks)
            report["warp_control"] = "warp_control.json"
        if accesses := qualify_accesses(design):
            _write(root / "warp_memory.json", accesses)
            report["warp_memory"] = "warp_memory.json"
        if fences := qualify_fences(design):
            _write(root / "warp_fences.json", fences)
            report["warp_fences"] = "warp_fences.json"
            if visibility := qualify_visibility(design, fences):
                _write(root / "warp_visibility.json", visibility)
                report["warp_visibility"] = "warp_visibility.json"
        if chains := qualify_chains(design, {}):
            _write(root / "register_chains.json", chains)
            report["register_chains"] = "register_chains.json"
        if registers := qualify_registers(design):
            _write(root / "lane_registers.json", registers)
            report["lane_registers"] = "lane_registers.json"
        if vectors := qualify_vectors(design):
            _write(root / "vector_registers.json", vectors)
            report["vector_registers"] = "vector_registers.json"
        if updates := generate_updates(root, design):
            report["stateful_equations"] = updates
        if fused := generate_fused(root, design):
            report["fused_equations"] = fused
        for group in ("fused_equations", "stateful_equations"):
            for row in report.get(group, ()):
                if "directory" in row:
                    folder = root / row["directory"]
                    row["artifacts"] = {p.name: sha256_file(p) for p in sorted(folder.iterdir()) if p.is_file()}
        lanes = qualify_lanes(design)
        mixed = qualify_mixed(design)
        if mixed["rows"]:
            _write(root / "mixed.json", mixed)
            report["mixed_equivalence"] = "mixed.json"
            outcomes = {row["mapping"]: row for row in mixed["rows"]}
            for mapping in mappings:
                if tile := outcomes.get(mapping["mapping"]):
                    mapping["virtual_tile"] = tile["status"]
                    if tile["status"] == "sampled":
                        forms = ["round_once"]
                        if tile["seeded"] and min(tile["logical_shapes"][0]) >= 3:
                            forms.append("cancellation")
                        mapping["status"] = "source_only"
                        mapping["source_cases"] = {}
                        for form in forms:
                            case = _mixed_product(root, design, tile, mixed["seed"], len(rows), form, lanes)
                            mapping["source_cases"][form] = len(rows)
                            if case["status"] != "checked":
                                mapping["status"] = "source_unchecked"
                            rows.append(case)
            for mapping in mappings:
                index = mapping.get("source_cases", {}).get("round_once")
                if index is not None and rows[index]["status"] == "checked":
                    mapping["mixed_window_case"] = len(rows)
                    rows.append(_mixed_window(root, design, rows, index))
        if lanes["rows"]:
            _write(root / "lanes.json", lanes)
            report["lane_equivalence"] = "lanes.json"
        if bundles:
            report["observations"] = _observations(design, bundles, root)
        _write(root / "support.json", report)
        (root / "README.md").write_text(_index(report))
        shutil.copyfile(
            Path(__file__).with_name("support_replay.py"),
            root / "tests/test_support.py",
        )
        root.rename(out)
    return report
