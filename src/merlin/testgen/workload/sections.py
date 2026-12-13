"""Draw PyTorch contraction capsules from the live operands of an application phase."""

from math import prod
from pathlib import Path

import numpy as np

from merlin.api import load_bundle, prepare
from merlin.common.digest import sha256_file, write_pretty_json
from merlin.compiler.discovery import discover
from merlin.contracts.numerics.recipes import floating_recipe
from merlin.oot.grading.qualify import choose, sites
from merlin.verification import reference
from merlin.verification.numerical import load_program


def _witnesses(support):
    """Choose a registry overload whose exported call actually reached this mapping."""
    from merlin.testgen.support.generate import _region_matches

    result = {}
    for row in support.get("cases", ()):
        if (row.get("source") == "registry" and row["form"] == "raw" and not row["batched"]
                and _region_matches(row, "raw", row["exit"])):
            result.setdefault(row["mapping"], row)
    return result


def _capture(folder, row, arrays, golden):
    import torch
    from m2m.api import convert

    from merlin.testgen.support.registry import Witness

    _, name, overload = row["overload"].split(".")
    op = getattr(getattr(torch.ops.aten, name), overload)
    module = Witness(op, row["widened"], "raw", (None, None))
    args = tuple(torch.from_numpy(a.copy()) for a in arrays)
    exported = torch.export.export(module, args)
    ir = convert(exported, args)
    ir.module.verify()
    if ir.opaque_calls:
        raise ValueError(f"opaque calls in application section: {ir.opaque_calls}")
    lowered, = reference.evaluate(ir.module, arrays)
    for observed in (module(*args).numpy(), exported.module()(*args).numpy(), lowered):
        np.testing.assert_array_equal(observed, golden, strict=True)
    folder.mkdir(parents=True)
    torch.export.save(exported, folder / "program.pt2")
    (folder / "program.mlir").write_text(ir.mlir_text)
    np.savez_compressed(folder / "tensors.npz", arg0=arrays[0], arg1=arrays[1], out0=golden)


def _quantized_panels(design, bundle, program, destination, count, max_macs):
    """Quantize live FP32 operand windows under each applicable mapping's own contract."""
    from merlin.testgen.quantization.floating import capture
    from merlin.testgen.workload.panel import NoEligiblePanel, panel_from_program

    captures, skipped = [], []
    for mapping in design.software["mappings"]:
        recipe = floating_recipe(design, mapping)
        if not recipe:
            continue
        tile = recipe["tile_mnk"]
        if prod(tile) > max_macs or len(captures) >= count:
            skipped.append({"mapping": mapping, "reason": "MAC budget" if prod(tile) > max_macs else "count limit"})
            continue
        try:
            lhs, rhs, source = panel_from_program(bundle, program, tile)
        except NoEligiblePanel as error:
            skipped.append({"mapping": mapping, "reason": str(error)})
            continue
        folder = destination / mapping
        capture(design, mapping, folder, logical_inputs=(lhs, rhs))
        captures.append((folder, {"kind": "torchao_float", "mapping": mapping, "parent": source}))
    return captures, skipped


def workload_sections(design, bundle_path, support, destination, *, count=3, max_macs=1 << 27):
    """Select distinct geometries first and check each against the captured parent output."""
    if count < 1 or max_macs < 1:
        raise ValueError("section count and maximum MACs must be positive")
    bundle = load_bundle(bundle_path)
    apps = [w for w in design.application.get("workloads", ()) if w.get("capture") == bundle.workload]
    if len(apps) != 1:
        raise ValueError(f"expected one app.py workload bound to {bundle.workload!r}")
    app = apps[0]
    phases = {app.get("capture_phases", {}).get(p, p): p for p in app["phases"]}
    if list(phases) != [p.name for p in bundle.programs]:
        raise ValueError("bundle programs differ from the phases bound by app.py")
    digest = sha256_file(bundle.path / "bundle.json")
    winners = _witnesses(support)
    captures, selections = [], []
    for program in prepare(bundle):
        phase = phases[program.name]
        selection = {"phase": phase, "prepared_sha256": program.prepared_sha256, "skipped": []}
        selections.append(selection)
        remaining = count
        if bundle.format == "fp32":
            panels, skipped = _quantized_panels(design, bundle, program, Path(destination) / program.name, count, max_macs)
            captures.extend((folder, dict(origin, phase=phase)) for folder, origin in panels)
            selection.update(quantized_panels=[c["mapping"] for _, c in panels], skipped=skipped)
            remaining -= len(panels)
            if not winners:
                continue
        report = discover(design, program.module, regions_only=True)
        admitted = {}
        for region in report["regions"]:
            if len(region["ops"]) == 1 and region["mapping"] in winners and not region["parameters"]:
                admitted.setdefault(region["ops"][0], region)
        available = [s for s in sites(program.module, program.name) if s.index in admitted]
        chosen, skipped = choose(available, remaining, 1, max_macs)
        selection.update(eligible=len(available), chosen=[s.index for s in chosen])
        selection["skipped"].extend(skipped)
        if not chosen:
            continue
        indices = {s.index for s in chosen}
        values = {}

        def observe(op, index, results, env, *, indices=indices, values=values):
            if index in indices:
                args = [np.array(env[id(v)], copy=True) for v in op.inputs]
                values[index] = args, np.array(results[0], copy=True)

        data = load_program(bundle.path, program.name, io_only=True)
        observed = reference.evaluate(program.module, data.arguments, substitute=observe)
        for output, expected in zip(observed, data.goldens, strict=True):
            np.testing.assert_array_equal(output, expected, strict=True)
        for site in chosen:
            region = admitted[site.index]
            row = winners[region["mapping"]]
            folder = Path(destination) / program.name / f"op-{site.index}"
            _capture(folder, row, *values[site.index])
            captures.append((folder, {
                "kind": "workload_section", "workload": app["id"], "phase": phase, "program": program.name,
                "bundle_sha256": digest, "parent_prepared_sha256": program.prepared_sha256,
                "parent_op": site.index, "parent_aten_sites": region["original_sites"],
                "shape_mkn": list(site.shape), "mapping": row["mapping"], "overload": row["overload"],
                "export_sha256": sha256_file(folder / "program.pt2"), "tensors_sha256": sha256_file(folder / "tensors.npz"),
            }))
    Path(destination).mkdir(parents=True, exist_ok=True)
    capture = {"workload": bundle.manifest["workload"], "environment": bundle.manifest.get("environment"),
               "frontend": bundle.manifest.get("m2m"), "input_files_sha256": {}}
    for key, value in capture["workload"].get("params", {}).items():
        if isinstance(value, str) and value and Path(value).is_absolute() and Path(value).is_file():
            capture["input_files_sha256"][key] = sha256_file(value)
    if (bundle.path / "recipe.json").is_file():
        capture["recipe_sha256"] = sha256_file(bundle.path / "recipe.json")
        (Path(destination) / "recipe.json").write_bytes((bundle.path / "recipe.json").read_bytes())
    write_pretty_json(Path(destination) / "selection.json", {"workload": app["id"], "bundle_sha256": digest,
                      "capture": capture, "count_per_phase": count, "max_macs": max_macs, "seed": 1, "phases": selections})
    return captures
