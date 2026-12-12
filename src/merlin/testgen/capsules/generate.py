"""Build replayable OOT test capsules from design arithmetic and program candidates."""

import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from merlin.common.digest import sha256_file, sha256_text, write_pretty_json
from merlin.compiler.discovery import discover
from merlin.compiler.frontend import ir
from merlin.contracts.dialects.virtual import virtual_tile_signatures
from merlin.oot.repository.manifest import load as load_oot
from merlin.testgen.capsules.finite_projections import projection_evidence
from merlin.testgen.capsules.proofs import ProofStore, program_proofs


def _program(design, root, folder, origin, store):
    source = (folder / "program.mlir").read_text()
    module = ir.parse(source)
    if origin["kind"] == "oot_quantization_section":
        from merlin.compiler.interface.tiles import verified_tile_values

        recipe = json.loads((folder / "recipe.json").read_text())
        verified_tile_values(module, [design], recipe, [origin["mapping"]])
    report = discover(design, module)
    if origin["kind"] == "pytorch_convolution" and not any(
            w["rule"] == "padded-dot" and w["mapping"] == origin["mapping"] for w in report.get("rewrite_candidates", ())):
        raise ValueError("the derived padded convolution did not match the packing law")
    links = program_proofs(design, module, report, folder, store)
    if origin["kind"] == "torchao_float":
        import numpy as np

        from merlin.compiler.discovery.finite_certificate import finite_tile_certificate

        ordered = [w for w in report.get("conditional_candidates", ()) if w["mapping"] == origin["mapping"]]
        if len(ordered) != 1:
            raise ValueError("the imported floating tile does not have one matching ordered reduction")
        profile = json.loads((folder / "recipe.json").read_text())
        with np.load(folder / "tensors.npz", allow_pickle=False) as tensors:
            concrete = finite_tile_certificate(profile, tensors["lhs_fp8"], tensors["rhs_fp8"], tensors["result_bf16"])
        origin["captured_words_proof"] = store.add(concrete)
        origin["captured_words"] = profile["tile_mnk"][0] * profile["tile_mnk"][1]
    write_pretty_json(folder / "candidates.json", report)
    write_pretty_json(folder / "proof-index.json", links)
    case = {"directory": folder.relative_to(root).as_posix(), "origin": origin,
            "program_sha256": sha256_text(source), "proof_links": len(links)}
    if (folder / "program.pt2").is_file():
        case["export_sha256"] = sha256_file(folder / "program.pt2")
    if projections := projection_evidence(design, module, report, folder, store):
        case["projections"] = projections
    if plans := report.get("conditional_row_tiles"):
        from merlin.testgen.quantization.row_tiles import (
            freeze_row_tiles,
            replay_row_tiles,
        )

        samples = []
        for i, plan in enumerate(plans):
            if origin["kind"] == "torchao_float_row_tiles" and origin["mapping"] == plan["mapping"]:
                sample = folder
                if (sample / "tiles.mlir").read_text() != plan["tile_program"]:
                    raise ValueError("recorded tile program differs from the discovered row tiling")
                numerical = {"status": "replayed", "checked_words": replay_row_tiles(sample)}
            else:
                sample = folder / f"row-tiles-{i}"
                sample.mkdir()
                shutil.copyfile(folder / "program.mlir", sample / "program.mlir")
                numerical = freeze_row_tiles(design, module, plan, sample)
            if numerical["status"] == "replayed":
                numerical["tensors_sha256"] = sha256_file(sample / "tensors.npz")
            samples.append({**numerical, "mapping": plan["mapping"], "directory": sample.relative_to(folder).as_posix()})
        case["row_tiles"] = samples
    return case


def _tile_case(design, root, mapping, signature):
    from random import Random

    from merlin.testgen.eqsat.rows import tile_row_experiment

    folder = root / "tiles" / mapping
    folder.mkdir(parents=True)
    m, n, k = signature.mnk
    # Finite normals of both signs are also valid signed integer bytes.
    rng = Random(0)
    for name, size in (("a0", m*k), ("a1", m*k), ("weight", n*k)):
        (folder / f"{name}.bin").write_bytes(bytes(rng.randrange(8, 120) | rng.choice((0, 128)) for _ in range(size)))
    result = tile_row_experiment(design, mapping, folder, inputs=folder)
    if not result.get("exact_output_elements") or not result["distinct_weights_refused"]:
        raise ValueError("tile packing capsule failed")
    write_pretty_json(folder / "execution.json", result)
    shutil.copyfile(folder / "source.mlir", folder / "program.mlir")
    return folder


def _calibrated_programs(design, root, mapping, case, quant_format):
    from merlin.api import prepare
    from merlin.testgen.quantization.calibrated_exit import (
        generate_calibrated_exit,
        supports_calibrated_exit,
    )
    from merlin.testgen.quantization.search import compare_profiles
    from merlin.testgen.workload import write_workload

    folder = root / "calibration" / mapping
    folder.mkdir(parents=True)
    workload = folder / "workload"
    write_workload(design, case["name"], workload, linear=True)
    # write_workload supplies eight deterministic independent calibration samples.
    runs = compare_profiles(design, str(workload), mapping, 8, {}, None, 256, folder / "profiles", quant_format=quant_format)
    # Keep the generated study portable after the staging directory is published.
    runs["workload"] = "../workload"
    write_pretty_json(folder / "profiles/search.json", runs)
    for profile in runs["variants"]:
        captured = folder / "profiles" / profile["directory"]
        if not profile["host_verification_ok"]:
            raise ValueError("calibrated TorchAO bundle failed reference verification")
        for index, program in enumerate(prepare(captured / "bundle")):
            phase = captured / f"phase-{index}"
            phase.mkdir()
            (phase / "program.mlir").write_text(program.prepared_text)
            yield phase, {"kind": "torchao", "application_case": case["name"], "phase": program.name,
                          "recipe_sha256": profile["recipe_sha256"], "bundle_sha256": profile["bundle_sha256"]}
        recipe = json.loads((captured / "bundle/recipe.json").read_text())
        if supports_calibrated_exit(recipe):
            narrowed = captured / "quantized-exit"
            generate_calibrated_exit(design, mapping, captured, workload, narrowed)
            thresholds = json.loads((narrowed / "thresholds.json").read_text())
            profile["calibrated_exit"] = {"status": thresholds["status"], "thresholds": "quantized-exit/thresholds.json"}
            write_pretty_json(folder / "profiles/search.json", runs)
            if thresholds["status"] != "equal_on_all_column_intervals":
                continue
            yield narrowed, {"kind": "calibrated_exit", "thresholds_sha256": sha256_file(narrowed / "thresholds.json"), "mapping": mapping, "application_case": case["name"],
                             "bundle_sha256": profile["bundle_sha256"], "recipe_sha256": profile["recipe_sha256"],
                             "calibration_sha256": sha256_file(narrowed / "calibration.json")}


def _build(design, root, programs, bundles, store, z3, section_bundles, calibrated_formats, provider_sections):
    from merlin.api import load_bundle, prepare
    from merlin.contracts.numerics.proof import (
        quantization_certificate,
        quantization_evidence,
    )
    from merlin.testgen.support import generate_support
    from merlin.testgen.workload.families import capture_profile, summarize

    quant = quantization_evidence(design)
    write_pretty_json(root / "quantization.json", quant)
    quant_proof = None
    if any(m["grids"] or m["floating_recipe"] for m in quant["mappings"].values()):
        quant_proof = store.add(quantization_certificate(quant))

    step = None
    if any(m["floating_recipe"] for m in quant["mappings"].values()):
        from merlin.compiler.discovery.certificate import PROOFS
        from merlin.compiler.discovery.finite_certificate import check_finite_step

        path = root / "proofs" / "FiniteStep.smt2"
        path.write_text((PROOFS / path.name).read_text())
        step = {"file": "proofs/FiniteStep.smt2", "sha256": sha256_file(path), "status": "emitted"}
        solver = z3 or shutil.which("z3")
        if solver:
            step.update(check_finite_step(path, solver))

    inputs = []
    if provider_sections:
        from merlin.testgen.quantization.section import capture_provider_sections

        for index, (provider, mapping, operands) in enumerate(provider_sections):
            folder = root / "provider-sections" / str(index)
            inputs.extend(capture_provider_sections(design, Path(provider), mapping, Path(operands), folder))
    support = {}
    if any(m["grids"] for m in quant["mappings"].values()):
        support = generate_support(design, root / "operators", bundles)
        for case in support["cases"]:
            if "directory" in case:
                inputs.append((root / "operators" / case["directory"], {"kind": "pytorch",
                               "overload": case["overload"], "form": case["form"], "mapping": case["mapping"]}))
    for mapping, signature in virtual_tile_signatures(design).items():
        if signature.mnk[0] >= 2:
            inputs.append((_tile_case(design, root, mapping, signature), {"kind": "virtual_tile", "mapping": mapping}))
    for mapping, numerical in quant["mappings"].items():
        if numerical["floating_recipe"]:
            from merlin.testgen.quantization.floating import capture
            from merlin.testgen.quantization.rounding import write_rounding_boundary
            from merlin.testgen.quantization.row_pair import capture_rows

            folder = root / "floating" / mapping
            folder.parent.mkdir(exist_ok=True)
            capture(design, mapping, folder)

            recipe = numerical["floating_recipe"]
            origin = {"kind": "torchao_float", "mapping": mapping}
            if boundary := write_rounding_boundary(folder, recipe):
                origin["rounding_boundary"] = {"file": boundary.name, "sha256": sha256_file(boundary)}
            inputs.append((folder, origin))
            if recipe["transpose_weights"] and min(recipe["tile_mnk"]) > 1:
                from merlin.testgen.quantization.floating import _inputs
                from merlin.testgen.quantization.tail import capture_tail

                a, w = _inputs(recipe)
                tail = root / "tails" / mapping
                # Truncate M and K by one and N by half to distinguish the two output axes.
                capture_tail(design, mapping, tail, a[:-1, :-1], w[:len(w) // 2, :-1].T)
                inputs.append((tail, {"kind": "torchao_float_tail", "mapping": mapping}))
            if recipe["transpose_weights"] and recipe["tile_mnk"][0] >= 2:
                for shared, name in ((True, "shared"), (False, "distinct")):
                    rows = root / "rows" / mapping / name
                    capture_rows(design, mapping, rows, shared_weights=shared)
                    inputs.append((rows, {"kind": "torchao_float_rows", "mapping": mapping,
                                          "shared_weights": shared}))
            if recipe["transpose_weights"]:
                from merlin.testgen.quantization.row_tiles import capture_row_tiles

                m, n, k = recipe["tile_mnk"]
                shapes = {(case["m"], case["seed"]) for case in design.application.get("matmuls", ())
                          if case["mapping"] == mapping and case["n"] == n and case["k"] == k and case["m"] > m}
                # One extra row discriminates correct tail selection when no declared workload covers this rule.
                for rows, seed in sorted(shapes or {(m + 1, 0)}):
                    folder = root / "row-tiles" / mapping / f"{rows}-{seed}"
                    capture_row_tiles(design, mapping, folder, seed=seed, rows=rows)
                    inputs.append((folder, {"kind": "torchao_float_row_tiles", "mapping": mapping,
                                            "logical_mnk": [rows, n, k], "seed": seed}))
            from merlin.testgen.matmul.floating import declared_recipe, write_declared

            for i, case in enumerate(design.application.get("matmuls", ())):
                if case["mapping"] == mapping and declared_recipe(design, case) is not None:
                    folder = root / "applications" / mapping / str(i)
                    write_declared(design, case, folder)
                    inputs.append((folder, {"kind": "declared_float_matmul", "mapping": mapping,
                                            "application_case": case["name"],
                                            "test_sha256": sha256_file(folder / "test.json")}))
        if numerical["grids"]:
            from merlin.testgen.capsules.padding import capture_padded
            folder = root / "convolutions" / mapping
            if capture_padded(design, mapping, folder):
                inputs.append((folder, {"kind": "pytorch_convolution", "mapping": mapping}))
            cases = [case for case in design.application.get("matmuls", ()) if case["mapping"] == mapping]
            from merlin.contracts.numerics.formats import mapping_formats
            if cases and mapping_formats(design, mapping)["static_int8_adapter"]["formats"]:
                inputs.extend(_calibrated_programs(design, root, mapping, cases[0], calibrated_formats.get(mapping)))
    for index, path in enumerate(programs):
        folder = root / "supplied" / str(index)
        folder.mkdir(parents=True)
        shutil.copyfile(path, folder / "program.mlir")
        inputs.append((folder, {"kind": "supplied_ir", "source": Path(path).name}))
    captures = {}
    selected = {w.get("capture") for w in design.application.get("workloads", ())}
    for index, path in enumerate(bundles):
        bundle = load_bundle(path)
        digest = sha256_file(bundle.path / "bundle.json")
        prepared = prepare(bundle)
        if bundle.workload in selected and digest not in captures:
            captures[digest] = capture_profile(design, bundle, prepared)
        for phase, program in enumerate(prepared):
            folder = root / "workloads" / str(index) / str(phase)
            folder.mkdir(parents=True)
            (folder / "program.mlir").write_text(program.prepared_text)
            inputs.append((folder, {"kind": "workload", "bundle_sha256": digest, "phase": program.name}))
    for index, bundle in enumerate(section_bundles):
        from merlin.testgen.workload.sections import workload_sections
        inputs.extend(workload_sections(design, bundle, support, root / "sections" / str(index)))
        digest = sha256_file(Path(bundle) / "bundle.json")
        if digest not in captures:
            captures[digest] = capture_profile(design, load_bundle(bundle))
    profile = {}
    if captures:
        from merlin.oot.grading.families import workload_witnesses

        report = summarize(design, list(captures.values()))
        write_pretty_json(root / "family-profile.json", report)
        profile = {"family_profile": "family-profile.json"}
        inputs.extend(workload_witnesses(report, root / "families"))
    cases = [_program(design, root, folder, origin, store) for folder, origin in inputs]
    return {"schema": "merlin.oot.capsules.v1", "target": design.name, "design_sha256": design.sha256,
            **profile, "quantization_proof": quant_proof, "finite_step": step, "programs": cases, "proofs": store.records}


def write_capsules(design, oot, *, programs=(), bundles=(), section_bundles=(), provider_sections=(), lean_project=None, lake="lake", z3=None,
                   calibrated_formats=None):
    from merlin.contracts import write_design
    from merlin.contracts.numerics.formats import mapping_formats, select_grid

    calibrated_formats = dict(calibrated_formats or {})
    cases = {case["mapping"] for case in design.application.get("matmuls", ())}
    for mapping, grid in calibrated_formats.items():
        if mapping not in cases:
            raise ValueError(f"no application matrix case for calibrated capsule mapping {mapping}")
        select_grid(mapping_formats(design, mapping), grid)
    oot = Path(oot)
    if load_oot(oot).target != design.name:
        raise ValueError("OOT target differs from the design")
    machine = json.loads((oot / "dialect/isa/machine.json").read_text())
    if machine["design_sha256"] != design.sha256:
        raise ValueError("OOT machine dialect was generated from a different design")
    out = oot / "tests" / "capsules"
    if out.exists() or out.is_symlink():
        raise FileExistsError(f"capsule destination already exists: {out}")
    with TemporaryDirectory(dir=out.parent, prefix=".capsules-") as tmp:
        root = Path(tmp) / "capsules"
        root.mkdir()
        snapshot = write_design(design, root / "section-design")
        report = _build(design, root, programs, bundles, ProofStore(root, lean_project, lake), z3, section_bundles,
                        calibrated_formats, provider_sections)
        report["design_snapshot"] = snapshot.name
        write_pretty_json(root / "index.json", report)
        shutil.copyfile(Path(__file__).with_name("capsule_replay.py"), root / "test_capsules.py")
        links = [f"- [{r['directory']}]({r['directory']}/proof-index.json) ({r['origin']['kind']})"
                 for r in report["programs"]]
        (root / "README.md").write_text(
            f"# {design.name} derivation capsules\n\n[Manifest](index.json) · [Quantization](quantization.json)\n\n"
            "Each program has its input IR, candidate report, and a proof index into the shared proofs directory. "
            "Run `python -m pytest tests/capsules` in the OOT with the capture environment active. "
            "Discovery replays against the included design snapshot. To check an external copy, set "
            "`MERLIN_DESIGN_SPEC` and, for authored views, `MERLIN_DESIGN_SPECIR_SOURCE`. "
            "Set `MERLIN_LEAN_PROJECT` and optionally `MERLIN_LAKE` for fresh kernel checks.\n\n"
            + "\n".join(links) + "\n")
        root.rename(out)
    return report
