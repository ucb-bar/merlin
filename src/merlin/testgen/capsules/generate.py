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
from merlin.testgen.capsules.proofs import ProofStore, program_proofs


def _program(design, root, folder, origin, store):
    source = (folder / "program.mlir").read_text()
    module = ir.parse(source)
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
    exports = [*folder.glob("*.pt2"), *folder.glob("tensors.npz"), *(folder / "pytorch").glob("*")]
    if exports:
        origin["pytorch"] = {p.relative_to(folder).as_posix(): sha256_file(p) for p in sorted(exports) if p.is_file()}
    return {"directory": folder.relative_to(root).as_posix(), "origin": origin,
            "program_sha256": sha256_text(source), "proof_links": len(links)}


def _tile_case(design, root, mapping, signature, frontend):
    from random import Random

    from merlin.testgen.eqsat.rows import tile_row_experiment

    folder = root / "tiles" / mapping
    folder.mkdir(parents=True)
    expected = None
    if frontend is not None:
        from merlin.testgen.quantization.authored import capture_rows

        args, expected = capture_rows(design, mapping, signature, folder / "pytorch", frontend)
        for name, operand in zip(("a0", "a1", "weight"), args, strict=True):
            (folder / f"{name}.bin").write_bytes(operand.tobytes())
    else:
        m, n, k = signature.mnk
        # The standalone IR proof also runs without a numerical frontend.
        rng = Random(0)
        for name, size in (("a0", m*k), ("a1", m*k), ("weight", n*k)):
            (folder / f"{name}.bin").write_bytes(bytes(rng.randrange(8, 120) | rng.choice((0, 128)) for _ in range(size)))
    result = tile_row_experiment(design, mapping, folder, inputs=folder)
    if expected is not None and (folder / "output.bin").read_bytes() != expected:
        raise ValueError("packed output differs from the captured PyTorch rows")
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


def _instruction_products(design, root, provider, frontend):
    """Exercise a bound instruction, then its rounded continuation with a reduction tail."""
    import numpy as np

    from merlin.compiler.interface.tiles import materialize_tiles, reuse_candidates
    from merlin.oot.repository.quantization import QuantizationProvider

    for mapping, spec in design.software["mappings"].items():
        policy = design.reduction_policy(mapping)
        if spec["operation"] != "matmul" or policy.get("reduction_cadence") != "per_instruction":
            continue
        authored = frontend is not None and spec["reduction"] in design.numerics.get("quantization", {})
        if not authored:
            if provider is None:
                continue
            capture = QuantizationProvider(provider, design)
        m, n, k = spec["tile"]
        rule = policy["accumulation"]
        if rule["instruction_k"] != k or not design.tile_storage(mapping)["fits"]:
            raise ValueError(f"{mapping}: instruction geometry or storage differs from the mapping")
        lengths = [k]
        roles = {stage["role"] for stage in spec["stages"]}
        if rule.get("continuation") == "seed_previous_bf16" and {"load_seed", "next_product"} <= roles:
            lengths.append(2 * k - 1 if k > 1 and rule.get("tail") == "positive_zero" else 2 * k)
        for depth in lengths:
            folder = root / "instructions" / mapping / str(depth)
            rng = np.random.default_rng(depth)
            lhs = rng.standard_normal((m, depth), dtype=np.float32)
            rhs = rng.standard_normal((depth, n), dtype=np.float32)
            if depth == k and "finite_max" in policy.get("encoding", {}):
                cap = policy["encoding"]["finite_max"]
                values = [cap, -cap, 0., -0., 1.0625, -1.1875]
                lhs.flat[:len(values)] = values[:lhs.size]
                rhs.flat[:len(values)] = values[:rhs.size]
            if authored:
                from merlin.testgen.quantization.authored import capture_reduction

                capture_reduction(design, mapping, folder, frontend, lhs, rhs, provider=provider)
            else:
                capture.capture(mapping, lhs, rhs, folder, full_reduction=True)
            module = ir.parse((folder / "program.mlir").read_text())
            recipe = json.loads((folder / "recipe.json").read_text())
            tiles = materialize_tiles(module, [design], recipe)
            reuse = reuse_candidates(ir.entry_function(module), [design])
            if len(tiles) != (depth + k - 1) // k or (depth > k and not any(
                    c["kind"] == "retain_rounded_partial" for c in reuse)):
                raise ValueError(f"{mapping}: captured tile chain does not cover the declared reduction")
            yield folder, {"kind": "instruction_product", "mapping": mapping, "logical_k": depth,
                           "reuse": reuse, "authored": authored}


def _build(design, root, programs, bundles, store, z3, section_bundles, calibrated_formats, quantization_provider, oot):
    from merlin.api import load_bundle, prepare
    from merlin.contracts.numerics.proof import (
        quantization_certificate,
        quantization_evidence,
    )
    from merlin.contracts.numerics.recipes import bf16_vector_recipes
    from merlin.testgen.support.generate import FLOATING_FORMS, generate_support
    from merlin.testgen.workload.families import capture_profile, summarize

    quant = quantization_evidence(design)
    write_pretty_json(root / "quantization.json", quant)
    quant_proof = None
    has_products = any(m["grids"] or m["floating_recipe"] for m in quant["mappings"].values())
    if has_products:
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
    frontend = oot if (oot / "frontend/spec").is_dir() else None
    if quantization_provider is not None or design.numerics.get("quantization"):
        inputs.extend(_instruction_products(design, root, quantization_provider, frontend))
    support = {}
    if any(s["operation"] == "matmul" for s in design.software["mappings"].values()) or bf16_vector_recipes(design):
        support = generate_support(design, root / "operators", bundles)
        for mapping in support["mappings"]:
            for item in mapping["obligations"]:
                if item["form"] in FLOATING_FORMS and item["status"] != "satisfied":
                    raise ValueError(f"{item['mapping']} {item['geometry']}: {item['reason']}")
        for case in support["cases"]:
            if "directory" in case:
                origin = {key: case[key] for key in ("overload", "form", "mapping", "geometry") if key in case}
                inputs.append((root / "operators" / case["directory"], {"kind": "pytorch", **origin}))
    for mapping, signature in virtual_tile_signatures(design).items():
        if signature.mnk[0] >= 2:
            reduction = design.software["mappings"][mapping]["reduction"]
            authored = quant["mappings"][mapping]["floating_recipe"] or (
                signature.seeded and reduction in design.numerics.get("quantization", {})
            )
            folder = _tile_case(design, root, mapping, signature, frontend if authored else None)
            inputs.append((folder, {"kind": "virtual_tile", "mapping": mapping}))
    for mapping, numerical in quant["mappings"].items():
        if numerical["floating_recipe"]:
            from merlin.testgen.quantization.floating import capture
            folder = root / "floating" / mapping
            folder.parent.mkdir(exist_ok=True)
            capture(design, mapping, folder)
            inputs.append((folder, {"kind": "torchao_float", "mapping": mapping}))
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


def write_capsules(design, oot, *, programs=(), bundles=(), section_bundles=(), lean_project=None, lake="lake", z3=None,
                   calibrated_formats=None, quantization_provider=None):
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
        report = _build(design, root, programs, bundles, ProofStore(root, lean_project, lake), z3,
                        section_bundles, calibrated_formats, quantization_provider, oot)
        write_pretty_json(root / "index.json", report)
        shutil.copyfile(Path(__file__).with_name("capsule_replay.py"), root / "test_capsules.py")
        links = [f"- [{r['directory']}]({r['directory']}/proof-index.json) ({r['origin']['kind']})"
                 for r in report["programs"]]
        (root / "README.md").write_text(
            f"# {design.name} derivation capsules\n\n[Manifest](index.json) · [Quantization](quantization.json)\n\n"
            "Each program has its input IR, candidate report, and a proof index into the shared proofs directory. "
            "Run `python -m pytest tests/capsules` in the OOT with the capture environment active. "
            "Set `MERLIN_DESIGN_SPEC` to replay discovery. For authored generation, use the projected "
            "views or also set `MERLIN_DESIGN_SPECIR_SOURCE` to the trusted SpecIR checkout. "
            "For external instruction captures set `MERLIN_QUANTIZATION_PROVIDER` to the trusted capture OOT. "
            "Set `MERLIN_LEAN_PROJECT` and optionally `MERLIN_LAKE` for fresh kernel checks.\n\n"
            + "\n".join(links) + "\n")
        root.rename(out)
    return report
