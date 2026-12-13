"""Derive executable PyTorch obligations for supported design semantics and search the ATen registry."""

from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
from xdsl.utils.exceptions import VerifyException

from merlin.compiler.discovery.space import analyze_dispatch
from merlin.contracts.numerics.arithmetic import bounded_signed_dot, signed_bounds
from merlin.contracts.numerics.readout import (
    SCALED,
    equivalent_round_clamp_orders,
    evaluate,
)
from merlin.contracts.numerics.recipes import (
    COLUMN_OPERATIONS,
    bf16_vector_recipes,
    column_stage,
    ordered_matrix_recipe,
)
from merlin.verification import reference
from merlin.verification.design_reference import matmul

FLOATING_FORMS = {"ordered", "ordered_relu", "bf16_relu", "ordered_bias_relu",
                  *(f"{prefix}_{stage}" for prefix in ("bf16", "ordered") for stage in COLUMN_OPERATIONS)}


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
        a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()
        for a, b in zip(actual, expected, strict=True)
    )


def _probe(root, design, mapping, op, widened, shape, batched, form, exit_name, index, *, seed=0):
    import torch
    from m2m.api import convert

    from merlin.testgen.support.registry import Witness

    row = {
        "overload": str(op),
        "widened": widened,
        "shape" if len(shape) == 2 else "shape_mkn": shape,
        "batched": batched,
        "form": form,
        "mapping": mapping,
        "exit": exit_name,
        "device_execution": "unverified",
    }
    options = {}
    if form in FLOATING_FORMS:
        from merlin.testgen.quantization.floating import (
            _model,
            floating_witness,
            view_dtype,
        )

        arrays, stored, golden = floating_witness(design, mapping, form, shape, seed)
        recipe = ordered_matrix_recipe(design, mapping) if len(shape) == 3 else None
        stages = form.split("_")[1:]
        model = _model(recipe, raw=True, stages=stages)
        args = tuple(torch.from_numpy(x).view(torch.bfloat16 if x.dtype == np.uint16 else torch.float8_e4m3fn)
                     for x in stored)
        if column_stage(stages) in ("bias", "subtract"):
            options["decompositions"] = {"aten.view.dtype": view_dtype}
        row["seed"] = seed
    else:
        arrays = stored = _inputs(shape, batched, form)
        args = tuple(torch.from_numpy(a.copy()) for a in arrays)
        output_format = design.numerics["readouts"][exit_name]["output"]
        output_bits = design.numerics["formats"][output_format]["bits"]
        model = Witness(op, widened, form, signed_bounds(output_bits))
    stage = "eager"
    try:
        with torch.no_grad():
            result = model(*args)
        outputs = result if isinstance(result, tuple) else (result,)
        wanted = [golden] if form in FLOATING_FORMS else _expected(design, mapping, exit_name, form, arrays)
        if not _exact([v.numpy() for v in outputs], wanted):
            return dict(row, status="different_numerics")
        row["eager_exact"] = True
        stage = "export"
        exported = torch.export.export(model, args)
        converted = convert(exported, args, **options)
        converted.module.verify()
        row["sites"] = converted.original_aten_sites
        if converted.opaque_calls:
            return dict(row, status="opaque", opaque=converted.opaque_calls)
        stage = "mlir_execution"
        observed = reference.evaluate(converted.module, arrays)
        if not _exact(observed, wanted):
            return dict(row, status="mlir_numerical_mismatch")
        row["mlir_exact"] = True
        stage = "discovery"
        space = analyze_dispatch(design, converted.mlir_text, converted.original_aten_sites)
        report = space["candidates"]
        if form.startswith("bf16_"):
            row["vectors"] = report.get("conditional_vectors", [])
        elif form in FLOATING_FORMS:
            row["matrices"] = report.get("conditional_matrices", [])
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
    (folder / "program.mlir").write_text(converted.mlir_text)
    _write(folder / "candidates.json", report)
    if row.get("matrices"):
        from merlin.testgen.support.virtual_dispatch import replay

        search, selected, observed = replay(design, converted.mlir_text, stored)
        if not _exact([observed], [golden]):
            raise ValueError(f"{mapping}: selected virtual dispatch differs from the independent golden")
        _write(folder / "dispatch-search.json", search)
        _write(folder / "selected-plan.json", selected)
        row["virtual_plan"] = "selected-plan.json"
        space["virtual_dispatch"] = {"search": "dispatch-search.json", "plan": row["virtual_plan"],
                                     "virtual_regions_executed": search["virtual_regions_executed"],
                                     "program_key": search["program_key"], "golden_exact": True}
    _write(folder / "placement.json", space)
    np.savez(
        folder / "tensors.npz",
        **{f"arg{i}": v for i, v in enumerate(stored)},
        **{f"out{i}": v for i, v in enumerate(wanted)},
    )
    row.update(
        directory=str(folder.relative_to(root)),
        status="checked",
        arguments=len(args),
        outputs=len(wanted),
        mlir_sha256=hashlib.sha256(converted.mlir_text.encode()).hexdigest(),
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
    return row


def _obligations(design, mapping, raw, bindings):
    """Each condition has an independent expected region predicate, independent of its observed candidates."""
    obligations = [
        ("raw", raw, True, "tile"),
        ("raw", raw, True, "tail"),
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


def _ordered_obligations(design, mapping):
    """A single crossing tail exercises all axes unless an application already does."""
    m, n, k = design.software["mappings"][mapping]["tile"]
    needs_tail = True
    for case in design.application["matmuls"]:
        if case["mapping"] != mapping:
            continue
        shape = case["m"], case["k"], case["n"]
        if all(size > tile and size % tile for size, tile in zip(shape, (m, k, n), strict=True)):
            needs_tail = False
        yield case["name"], shape, case["seed"]
    if needs_tail:
        # Keep the axes asymmetric without accidentally making a small tile divide its test extent.
        yield "tail", (m + 1, k + (2 if k > 2 else 1), n + (3 if n > 3 else 1)), 0


def _floating_obligation(root, design, rows, mapping, geometry, shape, seed, *, lane=None, epilogue=None):
    """Use the same support probe for a standalone BF16 lane or a matrix with an optional exit."""
    sources = []
    if len(shape) == 2:
        op = "aten.relu.default" if epilogue == "relu" else f"aten.{lane['operation']}.Tensor"
        form, output = f"bf16_{epilogue}", "fp32.raw"
    else:
        spec = design.software["mappings"][mapping]
        sources.extend([f"sw.mappings.{mapping}", f"nums.reductions.{spec['reduction']}"])
        form = f"ordered_{epilogue}" if lane else "ordered"
        op, output = "ordered-fp8", spec["result"]["application"]["dtype"]
    index = len(rows)
    row = _probe(root, design, mapping, op, False, shape, False, form, output, index, seed=seed)
    row.update(source="obligation", geometry=geometry)
    rows.append(row)
    item = {"form": form, "mapping": mapping, "exit": output, "geometry": geometry,
            "expect_match": True, "case": index, "sources": sources}
    if lane:
        sources.append(f"isa.{lane['instruction']}")
        if "activation" in lane:
            sources.append(f"isa.{lane['activation']}")
        item["dispatches"] = lane["dispatches"]
    item["status"] = "satisfied" if satisfies(row, item) else "unmet"
    return item


def _mapping(root, design, name, operators, rows):
    import torch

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
    if recipe := ordered_matrix_recipe(design, name):
        from merlin.testgen.support.registry import ordered_screens

        m, n, k = spec["tile"]
        result["screens"] = list(ordered_screens(operators, (m + 1, k + 2, n + 3), recipe))
        # A binary ATen mm does not specify per-step rounding. Probe the explicit recurrence.
        for geometry, shape, seed in _ordered_obligations(design, name):
            result["obligations"].append(_floating_obligation(root, design, rows, name, geometry, shape, seed))
        # MLSys PF00/PF03 and AT5/BT1 (e7df771e8). The composed exit also tests
        # adding bias exactly once across panels, so avoid a duplicate PF03 case.
        exits = bf16_vector_recipes(design, name)
        m, n, k = spec["tile"]
        for epilogue, lane in exits.items():
            depths = [("tile", k)]
            if epilogue in ("scale", "subtract"):
                depths = [("two_panels", 2 * k)]
            elif epilogue != "bias" or "bias_relu" not in exits:
                depths.append(("two_panels", 2 * k))
            for geometry, depth in depths:
                result["obligations"].append(
                    _floating_obligation(root, design, rows, name, geometry, (m, depth, n), 0,
                                         lane=lane, epilogue=epilogue)
                )
        return dict(result, status="probed")
    if not raw_exits or not bounded_signed_dot(design, name, spec["tile"][2]):
        return dict(result, status="no_generator_for_mapping")
    raw = raw_exits[0]
    from merlin.testgen.support.registry import screen

    m, n, k = spec["tile"]
    tile = (m, k, n)
    tail = (m + 1, k + 2, n + 3)
    if max(tail) > 128 or not bounded_signed_dot(design, name, tail[1]):
        return dict(result, status="outside_probe_bounds")
    winners = {}
    for batched in (False, True):
        for widened in (False, True):
            candidates, outcomes = screen(operators, tail, batched, operand_dtype=torch.int32 if widened else torch.int8,
                                          result_dtype=torch.int32)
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
        if form != "raw" or geometry == "tile":
            index = len(rows)
            rows.append(
                _probe(
                    root,
                    design,
                    name,
                    op,
                    widened,
                    tile if geometry == "tile" else tail,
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
    return dict(result, status="probed")


def satisfies(row, obligation):
    form = obligation["form"]
    if form.startswith("bf16_"):
        return row["status"] == "checked" and any(
            plan["instruction"] == obligation["mapping"] and plan["tile"] == list(row["shape"])
            and set(plan["dispatches"]) == set(obligation["dispatches"])
            for plan in row["vectors"]
        )
    if form in FLOATING_FORMS:
        m, k, n = row["shape_mkn"]
        return row["status"] == "checked" and any(
            plan["mapping"] == obligation["mapping"] and plan["logical_mnk"] == [m, n, k] and plan["blocks"]
            and plan.get("epilogue") == (form.partition("_")[2] or None)
            and set(plan.get("dispatches", ())) == set(obligation.get("dispatches", ()))
            for plan in row["matrices"]
        )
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
            "Each row below is one registry call on tail-shaped inputs. A matched region carries the call's "
            "exported provenance. CPU output and interpreted MLIR must equal the independent design reference. "
            "Device execution is unverified. Open a case’s `candidates.json` and inspect the region’s "
            "`derivation` for the scalar equations, reduction bounds, and any scaled readout identity."
        ),
        "",
        "| Mapping | Overload | Batch | Widen inputs | Sample evidence |",
        "| --- | --- | --- | --- | --- |",
    ]
    for row in report["cases"]:
        if row.get("source") != "registry":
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
    if "observations" in report:
        lines += [
            "",
            "[Coverage of supplied workload captures](workload-coverage.json)",
        ]
    return "\n".join(lines) + "\n"


def generate_support(design, out, bundles=()):
    import torch

    from merlin.testgen.support.registry import binary_schemas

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
            _mapping(root, design, name, operators, rows)
            for name in design.software["mappings"]
        ]
        for epilogue, lane in bf16_vector_recipes(design).items():
            name = lane["instruction"]
            item = _floating_obligation(root, design, rows, name, "tile", lane["tile"], 0,
                                        lane=lane, epilogue=epilogue)
            mappings.append({"mapping": name, "status": "probed", "obligations": [item],
                             "screens": [], "unbound_readouts": [], "unmodeled_bound_readouts": []})
        report = {
            "schema": "merlin.design_support",
            "design_sha256": design.sha256,
            "torch": str(torch.__version__),
            "registry_overloads": len(inventory),
            "binary_functional_schemas": [str(op) for op in operators],
            "domain": "CPU binary registry calls on signed i8 inputs, ordered FP8 products with per-step "
            "BF16 rounding, BF16 column operations and ReLU, as supported by the design",
            "mappings": mappings,
            "cases": rows,
        }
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
