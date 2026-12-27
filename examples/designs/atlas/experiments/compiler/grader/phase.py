"""Replay a frozen FP32 capture with real device readbacks and an untimed PyTorch host."""

import argparse
import json
import os
from collections import Counter
from math import prod
from pathlib import Path
from runpy import run_path

from merlin.api import load_bundle
from merlin.common import cpu_pool
from merlin.common.digest import sha256_bytes, sha256_file, write_pretty_json
from merlin.compiler.interface.tiles import reference_recipe
from merlin.compiler.quantization.capture import export_tiles, write_capture
from merlin.contracts import load_design
from merlin.oot.engines import declarations
from merlin.oot.grading import image_panel
from merlin.oot.repository import hooks
from merlin.testgen.quantization.authored import (
    check_source,
    configure_replay,
    replay_outlined,
)
from merlin.verification.numerical import FloatPolicy, compare, load_program
from merlin.verification.tile import exact_words

if __package__:
    from . import placed
else:
    import placed


def study_for(bundle, program):
    """Only workloads and recipes sealed at preparation may be replayed."""
    panel = placed.ROOT / "grader/workload/panel.json"
    pins = json.loads((placed.ROOT / "grader/held-out.json").read_text())
    if sha256_file(panel) != pins["workload"]:
        raise ValueError("workload panel differs from its prepared roster")
    record, _ = image_panel.load_panel(panel)
    digest = sha256_file(bundle / "bundle.json")
    for member in record["evidence"]:
        path = panel.parent / member["path"]
        if path.name == "study.json":
            study = json.loads(path.read_text())
            if (study["bundle_sha256"] == digest
                    and study["pytorch_sources"].get(program.name) == program.file_sha256("source.pt2")):
                return study, record["runner_sha256"]
    raise ValueError("phase is not part of the prepared workload")


def compile_call(repo, design, device, args, expected, directory, protected):
    source, converted = export_tiles(device, args)
    bundle = directory / "bundle"
    write_capture(bundle, "forward", converted, expected, recipe=reference_recipe(design, placed.SEEDED), export=source)
    result = hooks.lower(repo, bundle, [design], directory / "placed")
    if not result["ok"] or not result["programs"]["forward"]["check"]:
        raise ValueError("compiler refused the checked placement")
    path = directory / "placed/forward"
    interface = path / "interface.mlir"
    context = json.loads((path / "context.json").read_text())
    context["quantization"]["path"] = "recipe.json"
    context["designs"] = {design.name: str(placed.ROOT / "spec")}
    image, signature = image_panel.compile_image(repo, interface, design, directory, context, protected, 300)
    return image, signature, interface


def coverage(program, study, sites, calls):
    """Count each source product once, even if its heads run in separate images."""
    seen = {site for call in calls for site in call["sites"]}
    products = [s for s in sites if s["site"] in seen and s.get("role") != "softmax"]
    candidates = [r for r in study["performance_candidates"].values() if r["program"] == program.name]
    source = program.record["census"]["float_contractions"]
    if sum(len(r["application_sites"]) for r in candidates) != source:
        raise ValueError("incomplete source product census")
    return {
        "source_products": source,
        "device_products": len(products),
        "source_macs": sum(prod(r["shape_mkn"]) * r["batch"] * len(r["application_sites"]) for r in candidates),
        "device_macs": sum(prod(map(int, s["result"]["shape"])) * int(s["args"][0]["shape"][-1]) for s in products),
        "device_softmax": sum(s["site"] in seen and s.get("role") == "softmax" for s in sites),
    }


def calibration_inputs(program, inputs, calibration):
    """Bind a second prepared observation of the same graph and stored weights."""
    other = load_bundle(calibration).program(program.name)
    study, _ = study_for(calibration, other)
    files = {"model.mlir", *(arg.tensor.file for arg in program.arguments if arg.kind != "input")}
    if program.arguments != other.arguments or any(program.file_sha256(f) != other.file_sha256(f) for f in files):
        raise ValueError("calibration needs the same graph and weights")
    _, samples = check_source(other, load_program(calibration, program.name, io_only=True))
    if all(exact_words(a.numpy(), b.numpy()) for a, b in zip(inputs, samples, strict=True)):
        raise ValueError("calibration and evaluation use the same inputs")
    return samples, study["bundle_sha256"]


def evaluate(repo, bundle, name, out, *, group_heads=False, group_projections=False, window_projections=False,
             calibration=None):
    program = load_bundle(bundle).program(name)
    study, pin = study_for(bundle, program)
    design = load_design(placed.ROOT / "spec")
    runner = declarations.option(placed.ROOT / "sims", "penguin-functional").locate("simulator")
    if design.sha256 != study["design_sha256"] or sha256_file(runner) != pin:
        raise ValueError("phase needs the prepared design and runner")
    private = json.loads((placed.ROOT / "run.json").read_text())["codex"]["deny_read"]
    captures = [bundle, calibration] if calibration else [bundle]
    protected = (*captures, out, placed.ROOT / "grader", runner.parent, *(placed.ROOT / path for path in private))
    configure_replay(captures)
    import torch
    from m2m.quantize.authored import rewrite

    from merlin.compiler.quantization.scaled import PackedProducts

    data = load_program(bundle, name, io_only=True)
    source, inputs = check_source(program, data)
    if calibration:
        samples, calibration_sha = calibration_inputs(program, inputs, calibration)
    else:
        samples, calibration_sha = inputs, study["bundle_sha256"]
    quantizer = run_path(str(placed.ROOT / "starter/frontend/torchao_quantizer.py"))["quantizer"]
    policy = study["quantization"]
    rule = quantizer(placed.SEEDED, calibration_samples=[samples], recipe=policy["recipe"])
    if rule.product.source != policy:
        raise ValueError("generated quantizer differs from the prepared policy")
    out.mkdir(parents=True)
    with torch.no_grad():
        graph, sites = rewrite(source, rule)
        write_pretty_json(out / "sites.json", sites)
        # Check the entire transformation against the original quantized computation.
        expected = torch.utils._pytree.tree_leaves(graph(*(x.clone() for x in inputs)))
        capacity = study["storage_bytes"] if group_projections else 0
        devices = rule.outline_attention(graph, group=group_heads)
        devices.extend(rule.outline_linears(graph, group_bytes=capacity))
    if not devices:
        raise ValueError("no device computations in the selected phase")

    def raw(value):
        return value.contiguous().view(torch.uint8).numpy().tobytes()

    images, calls, totals = {}, [], Counter()

    def launch(device, args, goldens):
        # Reuse a compiled program, never its live frame, readbacks or verdict.
        key = device.program_key()
        if key not in images:
            path = out / f"image-{len(images)}"
            images[key] = compile_call(repo, design, device, args, goldens, path, protected)
        image, signature, interface = images[key]
        destination = out / f"call-{len(calls)}"
        with cpu_pool.slot(label="simulate phase image"):
            row = placed.check(image, [raw(x) for x in args], [raw(y) for y in goldens], destination,
                               runner=runner, runner_sha256=pin, interlocked=False, timeout=300,
                               design=design, signature=signature, interface=interface)
        if not row["passed"] or row["launches"] != 1:
            raise ValueError("phase requires a verified launch per image")
        profile = row["profile"]
        counts = ("logical_dispatches", "launches", "issued_macs", "dma_read_bytes", "dma_write_bytes")
        totals.update({k: profile[k] for k in counts})
        if "rtl_cycles" in profile:
            totals["atlas_core_cycles"] += profile["rtl_cycles"]
        totals["penguin_cycles"] += row["cycles"]
        calls.append({"sites": device.source_sites, "image": interface.relative_to(out).parts[0],
                      "compile_sha256": image.compile_sha256,
                      "verification_sha256": sha256_file(destination / "verification.json")})
        return tuple(torch.from_numpy(words).view(torch.bfloat16) for words in placed.readbacks(image, design, destination))

    def execute(device, args, goldens):
        if not window_projections or not isinstance(device, PackedProducts):
            return launch(device, args, goldens)
        outputs = []
        for part, operands in device.windows(args, study["storage_bytes"]):
            start = len(outputs)
            outputs.extend(launch(part, operands, goldens[start:start + len(part.chains)]))
        return tuple(outputs)

    actual = replay_outlined(graph, inputs, devices, execute)
    outputs = []
    for value, golden, original in zip(actual, expected, data.goldens, strict=True):
        if not exact_words(value.numpy(), golden.numpy()):
            raise ValueError("phase output differs from its quantized PyTorch reference")
        accuracy = compare(value.numpy(), original, FloatPolicy())
        outputs.append({"sha256": sha256_bytes(value.numpy().tobytes()),
                        "fp32": {k: accuracy[k] for k in ("exact", "cosine", "rel_l2", "max_abs") if k in accuracy}})
    if not calls:
        raise ValueError("phase produced no checked device calls")
    report = {"program": name, "bundle_sha256": study["bundle_sha256"], "quantization": policy,
              "calibration_sha256": calibration_sha,
              "panel_sha256": sha256_file(placed.ROOT / "grader/workload/panel.json"),
              "group_heads": group_heads, "group_projections": group_projections,
              "window_projections": window_projections,
              "quantized_exact": True, "outputs": outputs, "images": len(images),
              "coverage": coverage(program, study, sites, calls), "device_only": dict(totals), "calls": calls}
    write_pretty_json(out / "summary.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, help="calibrate on a different prepared observation")
    parser.add_argument("--program", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--group-heads", action="store_true", help="share proven common key, value and mask panels")
    parser.add_argument("--group-projections", action="store_true", help="share live inputs across adjacent projections")
    parser.add_argument("--window-projections", action="store_true", help="split large projections at output boundaries")
    args = parser.parse_args()
    repo = Path(os.environ["MERLIN_LOOP_WORKSPACE"]).resolve()
    report = evaluate(repo, args.bundle.resolve(), args.program, args.out.resolve(),
                      group_heads=args.group_heads, group_projections=args.group_projections,
                      window_projections=args.window_projections,
                      calibration=args.calibration.resolve() if args.calibration else None)
    print(json.dumps({k: v for k, v in report.items() if k != "calls"}))


if __name__ == "__main__":
    main()
