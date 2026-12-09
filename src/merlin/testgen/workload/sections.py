"""Draw PyTorch contraction capsules from the live operands of an application phase."""

from pathlib import Path

import numpy as np

from merlin.api import load_bundle, prepare
from merlin.common.digest import sha256_file, write_pretty_json
from merlin.compiler.discovery import discover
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
        report = discover(design, program.module, regions_only=True)
        admitted = {}
        singleton = set()
        unparameterized = set()
        for region in report["regions"]:
            if len(region["ops"]) != 1:
                continue
            index = region["ops"][0]
            singleton.add(index)
            if not region["parameters"]:
                unparameterized.add(index)
                if region["mapping"] in winners:
                    admitted.setdefault(index, region)
        observed_sites = sites(program.module, program.name)
        available = [s for s in observed_sites if s.index in admitted]
        chosen, skipped = choose(available, count, 1, max_macs)
        rejected = []
        for site in observed_sites:
            if site.index in admitted:
                continue
            if site.index not in singleton:
                reason = "no singleton target region"
            elif site.index not in unparameterized:
                reason = "only parameterized target regions"
            else:
                reason = "target mapping has no checked registry witness"
            rejected.append({**site.describe(), "op_index": site.index, "reason": reason})
        selections.append({"phase": phase, "contractions": len(observed_sites), "eligible": len(available),
                           "chosen": [s.index for s in chosen], "skipped": skipped, "rejected": rejected,
                           "prepared_sha256": program.prepared_sha256})
        if not chosen:
            continue
        indices = {s.index for s in chosen}
        values = {}

        def observe(op, index, results, env):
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
