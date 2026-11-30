"""Compare design-derived TorchAO profiles on the same workload inputs."""

import json
import tempfile
from itertools import product
from pathlib import Path

from merlin.api import load_bundle, verify
from merlin.common.digest import canonical_sha256, write_pretty_json
from merlin.contracts.numerics.formats import mapping_formats, select_grid
from merlin.contracts.numerics.readout import ACTIVATION_OBSERVERS, recipe
from merlin.oot.repository import hooks, manifest
from merlin.testgen.support.dispatch import report_bundles


def compare_profiles(
    design, workload, mapping, count, overrides, oot, limit, out, *, quant_format=None
):
    from m2m.capture import capture
    from m2m.workload import load_workload

    if out.exists() or out.is_symlink():
        raise FileExistsError("quantization search requires a fresh output directory")
    app = next(
        (w for w in design.application["workloads"] if w["id"] == workload), None
    )
    if app and not app.get("capture"):
        raise ValueError(f"{workload} has no framework capture binding")
    if not app and not Path(workload).is_dir():
        raise ValueError(
            "select an application workload ID or a local model2MLIR workload directory"
        )
    if not app and count is None:
        raise ValueError("a local workload requires --calibration-count")
    formats = mapping_formats(design, mapping)
    if quant_format == "all":
        if formats["static_int8_adapter"]["limitation"]:
            raise ValueError(formats["static_int8_adapter"]["limitation"])
        grids = [
            g
            for g in formats["integer_grids"]
            if g["format"] in formats["static_int8_adapter"]["formats"]
        ]
    else:
        grids = [select_grid(formats, quant_format)[0]]
    skipped = []
    if (
        app
        and app.get("quantization", {}).get("runtime_products")
        and quant_format == "all"
    ):
        skipped = [
            g["format"] for g in grids if g["activation_bits"] != g["operand_port_bits"]
        ]
        grids = [g for g in grids if g["format"] not in skipped]
    if not grids:
        raise ValueError(
            "no inferred grid is compatible with the workload capture policy"
        )
    source = load_workload(app["capture"] if app else workload, overrides)
    schemes = None
    if oot:
        configuration = hooks.load(oot, manifest.load(oot))
        if configuration.problems or configuration.schemes is None:
            raise ValueError(
                f"cannot read OOT quantization schemes: {configuration.problems}"
            )
        schemes = configuration.schemes
    phases = (
        [app.get("capture_phases", {}).get(p, p) for p in app["phases"]]
        if app
        else None
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        dir=out.parent, prefix=".quant-search-"
    ) as temporary:
        root = Path(temporary) / "study"
        root.mkdir()
        variants = []
        baseline = None
        for grid, observer in product(grids, ACTIVATION_OBSERVERS):
            policy = recipe(
                design,
                mapping,
                workload=app["id"] if app else None,
                calibration_count=count,
                observer=observer,
                quant_format=grid["format"],
            )
            folder = (
                root / observer
                if quant_format is None
                else root / grid["format"] / observer
            )
            folder.mkdir(parents=True)
            path = capture(source, format="int8", out=folder / "bundle", recipe=policy)
            bundle = load_bundle(path)
            pinned = bundle.manifest["quantization"]["recipe"]
            stored = json.loads((path / "recipe.json").read_text())
            body = {
                k: v for k, v in stored.items() if k not in {"why", "recipe_sha256"}
            }
            if (
                pinned["path"] != "recipe.json"
                or stored != policy
                or pinned["sha256"] != canonical_sha256(body)
                or pinned["sha256"] != policy["recipe_sha256"]
            ):
                raise ValueError("capture did not use the derived recipe")
            records = bundle.manifest["programs"]
            if phases is not None and [r["name"] for r in records] != phases:
                raise ValueError("captured program roster differs from app.py")
            fixtures = {}
            for record in records:
                files = record["files"]
                # A phase that stays in float stores its original outputs once.
                if "reference_fp32.npz" in files:
                    reference = "reference_fp32.npz"
                elif record["quantization"]["integer_contractions"] == 0:
                    reference = "outputs.npz"
                else:
                    raise ValueError(
                        f"{record['name']}: missing original float reference"
                    )
                fixtures[record["name"]] = {
                    "inputs.npz": files["inputs.npz"]["sha256"],
                    "reference_fp32.npz": files[reference]["sha256"],
                }
            if baseline is not None and fixtures != baseline:
                raise ValueError(
                    "observers were evaluated on different example inputs or FP32 references"
                )
            baseline = fixtures
            verification = verify(bundle)
            space = report_bundles(design, [path], limit=limit)
            for row in space["programs"]:
                row["bundle"] = "bundle"
            write_pretty_json(folder / "dispatch.json", space)
            write_pretty_json(folder / "verification.json", verification)
            refusals = (
                hooks.admit_recipe(schemes, policy) if schemes is not None else None
            )
            programs = []
            for record, dispatch in zip(records, space["programs"], strict=True):
                check = verification["programs"][record["name"]]
                programs.append(
                    {
                        "name": record["name"],
                        "quantization": record["quantization"],
                        "census": record["census"],
                        "candidate_regions": len(dispatch["candidates"]["regions"]),
                        "captured_outputs_exact": bool(check["capture"])
                        and all(r.get("exact", False) for r in check["capture"]),
                    }
                )
            variants.append(
                {
                    "format": grid["format"],
                    "directory": folder.relative_to(root).as_posix(),
                    "observer": observer,
                    "recipe_sha256": policy["recipe_sha256"],
                    "bundle_sha256": space["programs"][0]["bundle_sha256"],
                    "programs": programs,
                    "host_verification_ok": verification["ok"],
                    "oot_refusals": refusals,
                }
            )
        report = {
            "schema": "merlin.torchao_search",
            "design_sha256": design.sha256,
            "workload": workload,
            "workload_config": bundle.manifest["workload"],
            "mapping": mapping,
            "settings": overrides,
            "oot": str(oot) if oot else None,
            "fixture_sha256": baseline,
            "variants": variants,
            "skipped_static_head_requires_full_width_activations": skipped,
        }
        write_pretty_json(root / "formats.json", formats)
        write_pretty_json(root / "search.json", report)
        lines = [
            "# TorchAO quantization comparison",
            "",
            "| Logical grid | Observer | Phase | Calibrated samples | Integer contractions | Candidate regions | Max absolute error vs FP32 | OOT scheme |",
            "|---|---|---|---:|---:|---:|---:|---|",
        ]
        for variant in variants:
            observer = variant["observer"]
            refused = variant["oot_refusals"]
            admission = (
                "unchecked"
                if refused is None
                else ("refused" if refused else "admitted")
            )
            for program in variant["programs"]:
                q = program["quantization"]
                lines.append(
                    f"| {variant['format']} | [{observer}]({variant['directory']}/dispatch.json) | {program['name']} | "
                    f"{q.get('calibration_samples', 0)} | {program['census']['integer_contractions']} | "
                    f"{program['candidate_regions']} | {(q.get('agreement') or {}).get('max_abs')} | {admission} |"
                )
        lines.extend(
            [
                "",
                "Each observer directory contains the model2MLIR bundle and independent host verification.",
                "Full-model quality and device execution require their own evidence.",
            ]
        )
        (root / "README.md").write_text("\n".join(lines) + "\n")
        root.rename(out)
    return report
