"""Evaluate declared quantization choices and qualify their captured interfaces."""

import json

import numpy as np

from merlin.api import load_bundle
from merlin.common.digest import sha256_file, write_pretty_json
from merlin.contracts import load_design
from merlin.contracts.applications import require_model_quality
from merlin.contracts.numerics.recipes import recipe
from merlin.testgen.workload.held_out import check_interface_cases
from merlin.verification.design_quality import _metrics, score_reference_metrics
from merlin.verification.numerical import load_program, read_npz


def _workload(design, name):
    declared = next((item for item in design.application["workloads"] if item["id"] == name), None)
    if declared is None:
        raise ValueError(f"{name}: unknown application workload for {design.name}")
    require_model_quality(declared)
    phase, = declared["phases"]
    if declared.get("repeats", {}).get(phase, 1) != 1:
        raise ValueError("qualification requires a single-invocation capture")
    return declared, declared.get("capture_phases", {}).get(phase, phase)


def _cohort(workload, roster, inputs, split):
    if sha256_file(roster) != workload["dataset"]["manifest_sha256"]:
        raise ValueError("the cohort manifest differs from the application spec")
    dataset = json.loads(roster.read_text())["models"][workload["id"]]
    members = [item["id"] for item in dataset["selection"] if item["split"] == split]
    if not members or len(members) != len(set(members)):
        raise ValueError(f"expected distinct samples in the {split} cohort")
    for member in members:
        relative = f"{split}/{member}/inputs.npz"
        path = inputs / relative
        if sha256_file(path) != dataset["derived"][relative]:
            raise ValueError(f"{relative} differs from the frozen input")
        with np.load(path, allow_pickle=False) as arrays:
            arguments = [arrays[f"in{i}"] for i in range(len(arrays.files))]
            yield member, arguments


def _run(model, arguments):
    import torch

    result = model(*(torch.from_numpy(value) for value in arguments))
    return [value.detach().numpy() for value in torch.utils._pytree.tree_leaves(result)]


def _quality_rows(workload, cohort, source, quantized):
    import torch

    policy = workload["quality"]
    phase, = workload["phases"]
    outputs = [item["output"] for item in policy["outputs"] if item["program"] == phase]
    rows = []
    with torch.inference_mode():
        for member, inputs in cohort:
            actual = _run(quantized, inputs)
            floating = _run(source, inputs)
            reference = [floating[index].astype(np.float64) for index in outputs]
            values = [actual[index].astype(np.float64) for index in outputs]
            rows.append({"sample": member, **_metrics(policy, values, reference, None)})
    return rows, score_reference_metrics(policy, rows)


def _captured_program(design, name, capture):
    workload, name = _workload(design, name)
    bundle = load_bundle(capture)
    if bundle.workload != workload["capture"] or [program.name for program in bundle.programs] != [name]:
        raise ValueError("capture interface differs from the application")
    return workload, bundle, bundle.program(name)


def check_quality(design, name, roster, inputs, capture, floating, deployed, *, split="sealed"):
    """Run the floating and deployed Torch exports on the same pinned cohort."""
    import torch

    workload, bundle, program = _captured_program(design, name, capture)
    fp32 = torch.export.load(floating).module()
    pt2e = torch.export.load(deployed).module()
    captured = load_program(bundle.path, program.name, io_only=True)
    reference_file = "reference_fp32.npz"
    if reference_file not in program.record["files"]:
        raise ValueError("capture does not pin the floating reference outputs")
    reference = read_npz(program.directory / reference_file)
    reference_outputs = [reference[result.tensor.key] for result in program.results]
    arguments = [value for arg, value in zip(program.arguments, captured.arguments, strict=True)
                 if arg.kind == "input"]
    with torch.inference_mode():
        for label, model, expected in (("deployed", pt2e, captured.goldens),
                                       ("FP32", fp32, reference_outputs)):
            for actual, golden in zip(_run(model, arguments), expected, strict=True):
                if (actual.shape != golden.shape or actual.dtype != golden.dtype
                        or actual.tobytes() != golden.tobytes()):
                    raise ValueError(f"{label} PyTorch export does not reproduce the captured result")
    rows, checks = _quality_rows(workload, _cohort(workload, roster, inputs, split), fp32, pt2e)
    return {
        "schema": "merlin.reference_quality.v1",
        "target": design.name,
        "design_sha256": design.sha256,
        "workload": workload["id"],
        "split": split,
        "scope": "CPU PyTorch: deployed export versus FP32 export",
        "sample_count": len(rows),
        "passed": all(item["pass"] or item.get("report_only", False) for item in checks),
        "samples": rows,
        "quality": checks,
        "sha256": {"cohort": sha256_file(roster), "capture": sha256_file(bundle.path / "bundle.json"),
                   "fp32": sha256_file(floating), "pt2e": sha256_file(deployed)},
    }


def screen_recipes(design, settings, workload_dir, calibration, roster, inputs, out):
    """Evaluate ordered, declared recipe choices on the visible cohort."""
    import torch
    from m2m.capture import quantize_program
    from m2m.quantize.recipe import load_recipe
    from m2m.workload import load_workload

    workload, program_name = _workload(design, settings["workload"])
    cohort = list(_cohort(workload, roster, inputs, settings["visible_split"]))
    source = load_workload(workload_dir, [f"calibration={calibration}"])
    if source.name != workload["capture"]:
        raise ValueError("model2MLIR workload differs from the selected application")
    out.mkdir(parents=True)
    results = {}
    selected = None
    for variant in settings["recipes"]:
        name = variant["id"]
        profile = recipe(design, settings["mapping"], workload=workload["id"],
                         weight_scale_columns=variant.get("channels_per_scale"),
                         integer_interlayer=variant.get("integer_interlayer", False))
        config = load_recipe(profile)
        program, = source.build()
        if program.name != program_name:
            raise ValueError("model2MLIR program differs from the selected application phase")
        quantized, stats, _, _ = quantize_program(program, config)
        if not stats["integer_contractions"]:
            raise ValueError(f"{name}: the recipe produced no integer contractions")
        export = torch.export.export(quantized, program.inputs)
        _, checks = _quality_rows(workload, cohort, program.module, export.module())
        destination = out / name
        destination.mkdir()
        write_pretty_json(destination / "recipe.json", profile | {"recipe_sha256": config.sha256})
        torch.export.save(export, destination / f"{program_name}.pt2")
        passed = all(item["pass"] or item.get("report_only", False) for item in checks)
        results[name] = {
            "weight_scale_columns": profile["weight"]["channels_per_scale"],
            "measurements": {rule["metric"]: rule for rule in checks},
            "passed": passed,
            "calibration_samples": stats["calibration_samples"],
            "integer_contractions": stats["integer_contractions"],
            "device_epilogues": stats["epilogue"]["rewritten"],
            "host_epilogues": len(stats["epilogue"]["kept"]),
            "recipe_sha256": config.sha256,
            "export_sha256": sha256_file(destination / f"{program_name}.pt2"),
        }
        if passed and selected is None:
            selected = name
    write_pretty_json(out / "visible.json", {
        "design_sha256": design.sha256, "sample_count": len(cohort), "split": settings["visible_split"],
        "roster_sha256": sha256_file(roster), "calibration_sha256": sha256_file(calibration),
        "selected_recipe": selected, "recipes": results,
    })


def check_interface(design, name, capture, lowered, roster, inputs, *, split="sealed"):
    """Execute the lowered interface and compare with the capture's deployed export."""
    workload, bundle, program = _captured_program(design, name, capture)

    def samples():
        for _, values in _cohort(workload, roster, inputs, split):
            value, = values
            yield value

    return check_interface_cases(bundle.path, lowered, program.name, samples()) | {
        "scope": "Merlin interface interpreter versus deployed PyTorch export",
        "design_sha256": design.sha256,
        "workload": workload["id"],
        "split": split,
    }


def _settings(path):
    record = json.loads(path.read_text())
    if record.get("schema") != "merlin.study_preparation.v1":
        raise ValueError("expected merlin.study_preparation.v1")
    settings = record["qualification"]
    for key in ("workload", "mapping", "visible_split", "held_out_split"):
        if not isinstance(settings[key], str) or not settings[key]:
            raise ValueError(f"qualification {key} must be a nonempty string")
    if settings["visible_split"] == settings["held_out_split"]:
        raise ValueError("visible and held-out cohorts need distinct splits")
    seen = set()
    for variant in settings["recipes"]:
        name = variant["id"]
        columns = variant.get("channels_per_scale", 1)
        if (not name.isidentifier() or name in seen or type(columns) is not int or columns < 1
                or type(variant.get("integer_interlayer", False)) is not bool
                or variant.keys() - {"id", "channels_per_scale", "integer_interlayer"}):
            raise ValueError(f"invalid or duplicate recipe choice {name!r}")
        seen.add(name)
    if not seen:
        raise ValueError("declare at least one recipe choice")
    return settings


def run(args):
    """Run one study qualification stage using the frontend environment."""
    design = load_design(args.design)
    settings = _settings(args.config)
    try:
        import torch
        import torch.ao.quantization.fx._decomposed  # noqa: F401 - registers saved PT2E operators
        if args.mode == "screen":
            from m2m import capture  # noqa: F401
    except ImportError as error:
        raise ValueError(f"study qualification needs the PyTorch and model2MLIR environment: {error}") from error

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.mode == "screen":
        screen_recipes(design, settings, args.workload, args.calibration, args.roster, args.inputs, args.out)
        return 0
    name, split = settings["workload"], settings["held_out_split"]
    if args.mode == "quality":
        capture = args.capture.parent if args.capture.name == "bundle.json" else args.capture
        result = check_quality(design, name, args.roster, args.inputs, capture,
                               args.floating, args.deployed, split=split)
    else:
        result = check_interface(design, name, args.capture, args.lowered, args.roster, args.inputs, split=split)
        result["sha256"]["cohort"] = sha256_file(args.roster)
    write_pretty_json(args.out, result)
    return int(args.mode == "interface" and not result["passed"])
