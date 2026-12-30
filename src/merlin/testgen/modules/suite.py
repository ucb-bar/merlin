"""Generate a repeatable workload per module and check its actual pre-OOT placement.

The design decides what a module tests: its products give the sizes and formats, and placement compares each computation with
the operations that it declares. Every matmul mapping that is not excluded gets a run of ``PRODUCT``, a module that is nothing
but one matmul, in which placement cannot choose another one.
The report says for every mapping whether a checked program placed it.
"""

import json
from collections import Counter, defaultdict
from pathlib import Path

from merlin.common.digest import sha256_file, write_pretty_json
from merlin.contracts.isa.policy import forbidden, instruction_uses
from merlin.contracts.numerics.arithmetic import floating, signed
from merlin.testgen.qualification.operations import catalog

PRODUCT = "matmul_edges"


def profiles(design, table):
    """Select a format and tile from the same admitted product, never from independent maxima."""
    banned = forbidden(design)
    usable, missing = {}, {}
    for name, op in table["mappings"].items():
        if op["family"] != "product":
            continue
        if blocked := sorted(set(instruction_uses(design, mapping=name)).intersection(banned)):
            missing[name] = "excluded by compiler policy: " + ", ".join(blocked)
            continue
        if not op["geometry"]:
            missing[name] = "no checked virtual tile"
            continue
        fmt = op["formats"]
        if (fmt["operand"], fmt["result"]) == (signed(8), signed(32)):
            operand, vector = "i8", "i32"
        elif (fmt["operand"], fmt["result"]) == (floating("fp8.e4m3.raw", 8), floating("bf16.raw", 16)):
            operand, vector = "f8E4M3FN", "bf16"
        else:
            missing[name] = "no source module recipe for this format pair"
            continue
        usable[name] = {"mkn": list(op["geometry"]), "operand": operand, "vector": vector}
        if codes := design.reduction_policy(name).get("encoding", {}).get("admitted_codes"):
            usable[name]["admitted"] = codes
    return usable, missing


def _workload(folder, name, profile, seed, sweep, files):
    folder.mkdir()
    (folder / "model.py").write_text("from merlin.testgen.modules.library import build\n")
    (folder / "workload.toml").write_text(
        'schema = "m2m.workload"\nname = "module_tests"\nentry = "model:build"\n'
        f'seed = {seed}\n\n[params]\nnames = {json.dumps([name])}\nmkn = {json.dumps(profile["mkn"])}\n'
        f'sweep = {json.dumps(sweep)}\nfiles = {json.dumps(files)}\n'
    )


def _coverage(mappings, missing, results):
    """What the checked programs did with each mapping. An ``offered`` one fits a program, but placement chose another one."""
    placed, offered = defaultdict(Counter), defaultdict(set)
    for module, row in results:
        for name in row["candidates"]:
            offered[name].add(module)
        for name, count in row["placements"].items():
            placed[name][module] += count
    return {name: {"modules": sorted(placed[name] or offered[name]), "dispatches": placed[name].total(), "status":
                   "excluded" if name in missing else "placed" if placed[name] else "offered" if offered[name] else "untested"}
            for name in mappings}


def _failure(row):
    if "refusal" in row:
        return row["refusal"]
    if not row.get("rewrite", {"ok": True})["ok"]:
        return "rewrite check failed"
    if not row["interface_check"]["ok"]:
        return "final interface check failed"
    if above := [error for error in row.get("device_arithmetic", ()) if not error["ok"]]:
        return "above the error limit of the design: " + ", ".join(
            f"{error['mapping']} {error['tile_rel_l2']:.4g} > {error['maximum']}" if error["same_nonfinite"]
            else f"{error['mapping']} has other infinities or NaNs" for error in above)
    return "source output outside tolerance"


def _products(design, mapping, workload, folder, signature, recipe, calibration_seed):
    """Use the same model-level quantizer as a prepared OOT. Keep unrelated modules on their source path."""
    import torch
    from m2m.workload import load_workload

    from merlin.compiler.interface.tiles import reference_recipe
    from merlin.compiler.quantization.torchao import is_product, module_quantizer
    from merlin.contracts.dialects.virtual import is_anchored
    from merlin.testgen.qualification.panel import compare_output
    from merlin.testgen.workload.pytorch_corpus import capture_cases
    from merlin.testgen.workload.study_quantization import _export_authored
    from merlin.testgen.workload.tile_references import reference_source
    from merlin.verification.numerical import FloatPolicy

    cases, comparisons = [], {}
    source = load_workload(workload)
    samples = None
    for program in source.build():
        model = torch.export.export(program.module, program.inputs)
        if not any(is_product(node) for node in model.graph.nodes):
            if cases:
                raise ValueError("a module sweep must use the same quantization contract throughout")
            return None, {}
        if samples is None:
            # Keep the exported parameters. Only the calibration inputs come from a separate draw.
            samples = {p.name: p.inputs for p in source.build(seed=calibration_seed)}
        quantizer = module_quantizer(design, mapping, model, samples[program.name], variant=recipe)
        directory = folder / "sources" / program.name
        graph = _export_authored(model, program.inputs, quantizer, directory)
        with torch.no_grad():
            expected = torch.utils._pytree.tree_leaves(program.module(*program.inputs))
            values = [value.numpy() for value in torch.utils._pytree.tree_leaves(graph(*program.inputs))]
        # Quantization error is separate from checking the compiler against the quantized graph.
        comparisons[program.name] = []
        for value, original in zip(values, expected, strict=True):
            metrics = compare_output(value, original.numpy(), FloatPolicy(), signature.mnk[:2])
            if "error" in metrics:
                raise ValueError(f"quantization changed an output: {metrics['error']}")
            if not torch.isfinite(original).all() or not torch.isfinite(torch.from_numpy(value)).all():
                raise ValueError("non-finite source or quantized module output")
            fields = ("exact", "max_abs", "rel_l2", "cosine", "tile", "tile_rel_l2")
            comparisons[program.name].append({k: metrics[k] for k in fields if k in metrics})
        cases.append((program.name, directory, program.inputs, values))
    kind = "anchored_fp8_bf16" if is_anchored(design, mapping) else "ordered_fp8_bf16"
    reference = {"kind": kind, "unit": design.name, "mapping": mapping, "output_shape": signature.mnk[:2]}
    bundle = capture_cases(folder, cases, tile_recipe=reference_recipe(design, mapping),
                           cpu_reference=reference, reference_source=reference_source(kind))
    return bundle, comparisons


def run_modules(design, out, *, names=None, mapping=None, seed=0, sweep=False, files=(), compiler=None,
                recipe=None, tolerance=0.0):
    """One refusal cannot remove the results of another module."""
    import torch
    from m2m.capture import capture

    from merlin.contracts.dialects.virtual import virtual_tile_signatures
    from merlin.testgen.qualification.panel import qualify

    from .library import registry

    if not 0 <= tolerance < 1:
        raise ValueError("expected a relative tolerance in [0, 1)")
    table = catalog(design)
    available, missing = profiles(design, table)
    if mapping is None and available:
        mapping = max(sorted(available), key=lambda key: max(available[key]["mkn"]))
    if mapping not in available:
        raise ValueError(f"no usable module profile for {mapping!r}, available={sorted(available)}, reasons={missing}")
    profile = available[mapping]
    signature = virtual_tile_signatures(design).get(mapping)
    calibration_seed = (seed + 1) % (1 << 32)
    products = recipe is not None
    if products:
        from merlin.compiler.quantization.anchored import scaling
        from merlin.contracts.dialects.virtual import is_anchored

        if not (signature and signature.seeded_fp8 and design.tile_storage(mapping)["fits"]):
            raise ValueError("a scaling recipe requires a seeded floating product")
        if is_anchored(design, mapping):
            scaling(design, mapping, recipe=recipe)
        elif recipe != "tensor":
            raise ValueError("the selected product only supports the tensor recipe")
    files = [str(Path(f).resolve(strict=True)) for f in files]
    examples = registry(files)
    names = list(names or sorted(examples))
    if len(names) != len(set(names)) or any(n not in examples or not n.isidentifier() for n in names):
        raise ValueError(f"expected distinct registered module names from {sorted(examples)}")
    out = Path(out)
    out.mkdir(parents=True)
    write_pretty_json(out / "operations.json", table)
    runs = {name: (name, mapping if name == PRODUCT else None) for name in names}
    if PRODUCT in names and not products:
        runs |= {f"{PRODUCT}_{other}": (PRODUCT, other) for other in sorted(available.keys() - {mapping})}
    rows, results = {}, []
    report = {
        "schema": "merlin.module_tests.v1", "design_sha256": design.sha256, "seed": seed,
        "source_profile": profile, "profile_mapping": mapping, "available_profiles": available, "tolerance": tolerance,
        "unavailable": missing, "sweep": sweep, "modules": rows, "device_execution": "unmeasured",
        "scope": "pre-OOT placement and the arithmetic of the specification; no simulator",
        "requested": names, "torch": str(torch.__version__),
        "library_sha256": {name: sha256_file(Path(__file__).with_name(name))
                           for name in ("library.py", "formats.py", "sizes.py")},
        "files": {path: sha256_file(Path(path)) for path in files},
    }
    for name, (module, product) in runs.items():
        folder = out / name
        folder.mkdir()
        workload = folder / "workload"
        _workload(workload, module, available[product or mapping], seed, sweep, files)
        stage = "capture"
        try:
            bundle, comparisons = None, {}
            if products:
                bundle, comparisons = _products(design, mapping, workload, folder, signature, recipe or "tensor",
                                                calibration_seed)
            if bundle is None:
                with (workload / "workload.toml").open("a") as config:
                    fmt = available[product or mapping]
                    config.write(f'\n[params.formats]\noperand = "{fmt["operand"]}"\nvector = "{fmt["vector"]}"\n'
                                 f'admitted = {json.dumps(fmt.get("admitted", []))}\n')
                bundle = capture(workload, format="as_authored", out=folder / "bundle", keep_exports=True, emit_fx=True)
            stage = "qualification"
            checked = qualify(design, bundle, folder / stage, elements={"bf16", "f8E4M3FN"},
                              repository=compiler, tolerance=tolerance, product=product)
            rows[name] = {key: checked[key] for key in (
                "programs", "checked", "exact_outputs", "checked_with_dispatch", "checked_placements",
                "without_checked_dispatch", "refused")}
            rows[name]["source"] = "torchao" if comparisons else "storage"
            if comparisons:
                rows[name]["fp32_comparison"] = comparisons
                rows[name]["calibration_seed"] = calibration_seed
                rows[name]["recipe"] = recipe or "tensor"
            programs = json.loads((folder / stage / "programs.json").read_text())
            results += [(module, programs[program]) for program in checked["checked_programs"]]
            rows[name]["failures"] = {
                program: _failure(row)
                for program, row in programs.items() if program not in checked["checked_programs"]
            }
        except (ValueError, RuntimeError, NotImplementedError) as exc:
            rows[name] = {"stage": stage, "refusal": f"{type(exc).__name__}: {exc}"}
        report["complete"] = len(rows) == len(runs)
        report["operations"] = _coverage(table["mappings"], missing, results)
        report["summary"] = {
            "module_refusals": sum("refusal" in row for row in rows.values()),
            **{field: sum(row.get(field, 0) for row in rows.values())
               for field in ("programs", "refused", "exact_outputs", "checked", "checked_with_dispatch")},
        }
        write_pretty_json(out / "report.json", report)
    return report


def pin_images(spec, out, runner, report):
    """Bind the entire selected suite. Never silently drop an unsupported or inexact case."""
    from merlin.common import paths
    from merlin.contracts import load_design
    from merlin.oot.grading.image_panel import create_panel

    design = load_design(spec)
    if report["design_sha256"] != design.sha256 or not report["complete"]:
        raise ValueError("expected a complete module suite for the selected design")
    facts_sha256 = None
    if design.software.get("timing", {}).get("register_holds"):
        facts = paths.env("MERLIN_RTL_FACTS")
        if not facts:
            raise ValueError("a timed image panel requires MERLIN_RTL_FACTS")
        facts_sha256 = sha256_file(Path(facts) / "facts.json")
    cases = []
    for name in report["modules"]:
        folder = out / name
        checked = folder / "qualification"
        for program, row in json.loads((checked / "programs.json").read_text()).items():
            if not row.get("exact") or not row.get("dispatches"):
                raise ValueError(f"{program} needs an exact dispatched interface for image grading")
            interface = checked / row["directory"] / program / "interface.mlir"
            cases.append((program, interface, folder / "bundle", program))
    create_panel(spec, runner, cases, out / "image-panel.json", facts_sha256=facts_sha256, programs=True)
